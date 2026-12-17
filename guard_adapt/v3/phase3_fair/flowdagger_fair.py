"""Spatially and instruction-conditioned noise for a completely frozen pi05."""
import hashlib
import json
import math
import time
from pathlib import Path

import jax
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from guard_adapt.v3.baselines.flowdagger_noise import FlowPolicy
from libero_probe.policy_worker import masked_mean


class SpatialNoiseHead(nn.Module):
    def __init__(self, visual_dim, language_dim, dimensions):
        super().__init__()
        self.visual_dim = visual_dim
        self.language_dim = language_dim
        self.dimensions = dimensions
        self.visual = nn.Conv2d(visual_dim, 24, kernel_size=1)
        self.language = nn.Sequential(nn.LayerNorm(language_dim), nn.Linear(language_dim, 96), nn.SiLU())
        self.project = nn.Sequential(nn.LayerNorm(2 * 16 * 24 + 96 + 8),
                                     nn.Linear(2 * 16 * 24 + 96 + 8, 256), nn.SiLU())
        self.residual = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 256))
        self.output = nn.Linear(256, 10 * dimensions)

    def forward(self, inputs):
        views, prompt, state = inputs.float().split([2 * 16 * self.visual_dim, self.language_dim, 8], dim=-1)
        tiles = views.reshape(-1, self.visual_dim, 16).transpose(1, 2)
        # Evaluate the shared 1x1 kernel as a per-tile matrix multiply. The
        # backward path then uses the same GEMM primitive as the MLP on replay.
        projected = F.linear(tiles, self.visual.weight[:, :, 0, 0], self.visual.bias)
        spatial = F.silu(projected).reshape(len(inputs), -1)
        x = self.project(torch.cat([spatial, self.language(prompt), state], -1))
        return self.output(x + self.residual(x)).reshape(-1, 10, self.dimensions)


class FairFlowPolicy(FlowPolicy):
    def set_arm(self, arm, seed=0, **kwargs):
        super().set_arm(arm, seed, **kwargs)
        self.feature_dims = None

    def features(self, shared):
        b, n, d = shared.images[0].shape
        assert n == 256 and shared.images[1].shape == (b, n, d)
        visual = []
        for tokens in shared.images[:2]:
            grid = tokens.transpose(1, 2).reshape(b, d, 16, 16)
            # A shared affine 1x1 projection commutes with averaging each 4x4 tile.
            # Pool first so the cached training set only stores 16 tiles per view.
            visual.append(F.avg_pool2d(grid.float(), kernel_size=4).flatten(1))
        language = shared.language
        valid = shared.mask[:, -language.shape[1]:]
        assert valid.shape == language.shape[:2] and valid.any(dim=1).all()
        self.feature_dims = d, language.shape[-1]
        return torch.cat([*visual, masked_mean(language, valid), shared.state[:, :8].float()], -1)

    def new_head(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.head_seed)
            self.head = SpatialNoiseHead(*self.feature_dims, self.locked["dimensions"]).to(self.device)

    @staticmethod
    def initial_noise(noise, prediction):
        assert prediction.shape[:2] == noise.shape[:2] and noise.shape[1:] == (10, 32)
        dimensions = prediction.shape[-1]
        if dimensions == 32:
            return prediction
        if dimensions != 7:
            raise ValueError(f"Unsupported noise shape {prediction.shape}")
        return torch.cat([prediction, noise[:, :, 7:]], dim=-1)

    def decode(self, prefix, initial):
        t = torch.ones(len(initial), device=self.device)
        x = initial
        for _ in range(10):
            x = x - .1 * self.net.denoise_step(*prefix, x, t)
            t = t - .1
        return x

    @torch.no_grad()
    def sample(self, observation, noise, *, bypass=None, monitor=True):
        shared = self.encode_frozen_vision(observation)
        lm = self.run_lm_from_vision(shared, tap=monitor)
        z = masked_mean(lm.hidden_states[15], shared.mask) if monitor else None
        prefix = (shared.state, shared.mask, lm.past_key_values)
        del lm
        initial = self.initial_noise(noise, self.head(self.features(shared))) if self.learned else noise
        return self.decode(prefix, initial), z

    @torch.no_grad()
    def invert(self, pairs, verify_seeds=None):
        batch = jax.tree.map(lambda *v: torch.cat(v), *[self.prepare(o) for o, _ in pairs])
        shared = self.encode_frozen_vision(batch)
        prefix = (shared.state, shared.mask, self.run_lm_from_vision(shared).past_key_values)
        lengths = torch.tensor([len(a) for _, a in pairs], device=self.device)
        mask = torch.arange(10, device=self.device)[None, :] < lengths[:, None]
        x = torch.cat([self.normalize(a) for _, a in pairs])
        t = torch.zeros(len(pairs), device=self.device)
        for _ in range(10):
            x = x + .1 * self.net.denoise_step(*prefix, x, t)
            t = t + .1
        errors = {}
        if verify_seeds is not None:
            assert len(verify_seeds) == len(pairs)
            noise = torch.cat([self._noise(seed) for seed in verify_seeds])
            for dimensions in (7, 32):
                y = self.decode(prefix, self.initial_noise(noise, x[:, :, :dimensions]))
                errors[dimensions] = []
                for raw, state, (_, target) in zip(y, batch.state, pairs, strict=True):
                    physical = self.native._output_transform(dict(state=state.cpu().numpy(), actions=raw.cpu().numpy()))["actions"]
                    errors[dimensions].append(np.abs(physical[:len(target)] - target))
        return self.features(shared).cpu(), x.contiguous().cpu(), mask.cpu(), errors

    def fit(self, human, success, seed):
        self.check_backbone()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        x, y, mask = self.dataset(human + success)
        cfg = self.locked
        y = y[:, :, :cfg["dimensions"]]
        if self.head is None:
            self.new_head()
        opt = torch.optim.AdamW(self.head.parameters(), lr=cfg["lr"])
        rng = torch.Generator(device=self.device).manual_seed(seed)
        n = 21 if success else 32
        losses = []
        for _ in range(cfg["steps"]):
            indices = torch.randint(len(human), (n,), generator=rng, device=self.device)
            if success:
                extra = torch.randint(len(human), len(x), (32 - n,), generator=rng, device=self.device)
                indices = torch.cat([indices, extra])
            pred = self.head(x[indices])
            valid = mask[indices]
            mse = ((pred - y[indices]).square().mean(-1) * valid).sum() / valid.sum()
            loss = mse + cfg["prior"] * pred.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        assert torch.isfinite(torch.stack(losses)).all()
        self.learned = True
        self.check_backbone()
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated(), batch=32,
                    last_loss=losses[-1].item(), trainable_head_parameters=sum(p.numel() for p in self.head.parameters()),
                    trainable_backbone_parameters=0, **cfg)

    def check_backbone(self):
        assert not self.adapters and all(not p.requires_grad and p.grad is None for p in self.net.parameters())

    def export_head(self):
        return {k: v.detach().to(device="cpu", dtype=torch.bfloat16).clone() for k, v in self.head.state_dict().items()}


def backbone_sha256(model):
    h = hashlib.sha256()
    for name, p in model.net.named_parameters():
        h.update(json.dumps([name, list(p.shape), str(p.dtype)]).encode() + b"\0")
        h.update(memoryview(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def load_lock(path):
    result = json.loads(Path(path).read_bytes())
    assert result["status"] == "PASS" and result["sealed_hits"] == 0
    assert result["implementation_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg = result["locked_configuration"]
    inv, sanity = result["inversion"], result["online"]
    assert cfg["dimensions"] == inv["selected_dimensions"] and cfg["dimensions"] in (7, 32)
    scores = {int(k):v["pooled_physical_mae"] for k,v in inv["rules"].items()}
    assert len(inv["samples"]) == 8 and all(math.isfinite(x) for x in scores.values())
    assert min(scores.values()) == scores[cfg["dimensions"]] < .05
    assert result["backbone_before_sha256"] == result["backbone_after_sha256"] and result["all_backbone_gradients_none"]
    assert sanity["actual_k"] == 5 and all(sanity["cohorts"][k]["sr"]["denominator"] == 20 for k in ("main","clean"))
    assert result["conditioning"]["passed"] and result["validation_mse"] == min(v["validation_mse"] for v in result["trials"])
    chosen = next(v for v in result["trials"] if v["config"] == cfg)
    assert chosen["validation_mse"] == result["validation_mse"]
    return dict(cfg)
