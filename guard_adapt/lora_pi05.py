"""Native rank-16 adapters and masked flow matching for the resident pi05."""
from __future__ import annotations

import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from guard_adapt.model import adapter_disabled

RANK = 16
LEARNING_RATE = 1e-4


class LoRALinear(nn.Module):
    """Frozen checkpoint projection with FP32 master weights, checkpoint-dtype matmuls."""
    def __init__(self, base, generator, rank=RANK):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.a = nn.Parameter(torch.empty(rank, self.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(self.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5), generator=generator)
        self.enabled = True
        self._inference_cast = None

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        base = self.base(x)
        if not self.enabled:
            return base
        if torch.is_grad_enabled():
            a, b = self.a.to(x.dtype), self.b.to(x.dtype)
        else:
            # A full rollout reuses unchanged factors for thousands of ODE steps.
            # Keep just the two low-rank casts, keyed by parameter versions.
            key = (x.dtype, self.a._version, self.b._version)
            if self._inference_cast is None or self._inference_cast[0] != key:
                self._inference_cast = key, self.a.to(x.dtype), self.b.to(x.dtype)
            _, a, b = self._inference_cast
        return base + F.linear(F.linear(x, a), b).to(base.dtype)


def set_arm(resident, arm, seed):
    if arm not in ("Base", "A", "B", "C", "D"):
        raise ValueError(f"Unknown arm {arm}")
    net = resident.net
    for path, layer in resident.adapters.items():
        parent, _, leaf = path.rpartition(".")
        setattr(net.get_submodule(parent), leaf, layer.base)
    resident.adapters.clear()
    resident.arm = "Base"
    if arm == "Base":
        return
    generator = torch.Generator(device=resident.device).manual_seed(int(seed))
    for path, module in list(net.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        expert = ".gemma_expert.model." in path or path in ("action_in_proj", "action_out_proj")
        lm = ".language_model.layers." in path
        post = lm and int(path.split(".language_model.layers.")[1].split(".")[0]) in (15, 16, 17)
        projector = ".multi_modal_projector." in path
        if expert or (arm == "B" and post) or (arm == "C" and projector) or (arm == "D" and lm):
            parent, _, leaf = path.rpartition(".")
            adapter = LoRALinear(module, generator)
            setattr(net.get_submodule(parent), leaf, adapter)
            resident.adapters[path] = adapter
    expected_prefix = {"A": 0, "B": 3, "C": 1, "D": 18}[arm]
    actual_prefix = len({path.split(".language_model.layers.")[1].split(".")[0]
                         for path in resident.adapters if ".language_model.layers." in path})
    actual_prefix += sum(".multi_modal_projector." in path for path in resident.adapters)
    if actual_prefix != expected_prefix or not any(".gemma_expert." in p for p in resident.adapters):
        raise RuntimeError(f"Unexpected adapter architecture {arm}: {actual_prefix} VLM components")
    resident.arm = arm


def update(policy, demos, anchors, clean_replay, success_replay, steps, seed):
    if policy.arm == "Base" or not len(demos) or steps < 1:
        raise ValueError("Each adapter update requires rescue observations and positive step count")
    rng = np.random.default_rng(seed)
    random_device = torch.Generator(device=policy.device).manual_seed(int(seed))
    params = [p for layer in policy.adapters.values() for p in (layer.a, layer.b)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.01, fused=True)
    order = {}
    frozen_prefixes = {}

    def draw(pool, key):
        if key not in order or not order[key]:
            order[key] = rng.permutation(len(pool)).tolist()
        return pool[order[key].pop()]

    def time_noise():
        # The native pi05 training time is 0.001 + 0.999 * Beta(1.5, 1.0).
        time_value = torch.tensor([0.001 + 0.999*rng.beta(1.5, 1.0)], device=policy.device, dtype=torch.float32)
        eps = torch.randn((1, 10, 32), generator=random_device, device=policy.device)
        return time_value, eps

    def frozen_prefix(obs):
        index = id(obs)
        if index not in frozen_prefixes:
            with torch.no_grad(), adapter_disabled(policy):
                value, _ = policy.prefix(policy.prepare(obs), tap=False)
            # Keep GPU memory bounded for long online pools. Callers retain
            # references to every observation, so Python object IDs stay unique.
            if len(frozen_prefixes) == 256:
                del frozen_prefixes[next(iter(frozen_prefixes))]
            frozen_prefixes[index] = value
        return frozen_prefixes[index]

    def student_prefix(obs):
        if policy.arm == "A":
            return frozen_prefix(obs)
        value, _ = policy.prefix(policy.prepare(obs), tap=False)
        return value

    def supervised(pair):
        obs, actions = pair
        target = policy.normalize(actions)
        t, eps = time_noise()
        x_tau = t[:, None, None] * eps + (1 - t[:, None, None])*target
        v = policy.net.denoise_step(*student_prefix(obs), x_tau, t)
        return F.mse_loss(v[:, :len(actions), :7], (eps-target)[:, :len(actions), :7])

    def anchor_loss(pair):
        obs, endpoint = pair
        base_action = torch.as_tensor(endpoint, device=policy.device, dtype=torch.float32).reshape(1, 10, 32)
        t, eps = time_noise()
        x_tau = t[:, None, None]*eps + (1-t[:, None, None])*base_action
        prefix = frozen_prefix(obs)
        with torch.no_grad(), adapter_disabled(policy):
            teacher = policy.net.denoise_step(*prefix, x_tau, t)
        v = policy.net.denoise_step(*student_prefix(obs), x_tau, t)
        return F.mse_loss(v[..., :7], teacher[..., :7])

    losses = []
    pools = [(demos, "human", supervised), (demos, "human", supervised)]
    if len(success_replay):
        pools.append((success_replay, "terminal_success", supervised))
    if len(clean_replay):
        pools.append((clean_replay, "labeled_clean", supervised))
    if len(anchors):
        pools.append((anchors, "base_anchor", anchor_loss))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        values = []
        for pool, key, loss_fn in pools:
            value = loss_fn(draw(pool, key)) / len(pools)
            value.backward()
            values.append(value.detach())
        losses.append(torch.stack(values).sum())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    for layer in policy.adapters.values():
        layer._inference_cast = None
    mean_loss = float(torch.stack(losses).mean().cpu())
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start, loss=mean_loss, steps=steps, rank=RANK,
                lr=LEARNING_RATE, samples_per_step=len(pools), human_per_step=2,
                ablated_clean_replay_per_step=int(bool(len(clean_replay))),
                success_replay_per_step=int(bool(len(success_replay))), anchor_per_step=int(bool(len(anchors))),
                peak_bytes=torch.cuda.max_memory_allocated(), reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                arm=policy.arm, prefix_cache="frozen-bounded-256")

