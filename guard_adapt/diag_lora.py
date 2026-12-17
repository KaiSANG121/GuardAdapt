"""Gate 0B-Diag adapters and single-backward, sixteen-example flow updates."""
import json
import math
import os
import time
from pathlib import Path

import jax
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from guard_adapt.lora_pi05 import LoRALinear as OriginalLoRA
from guard_adapt.model import ResidentPolicy, adapter_disabled
from libero_probe.policy_worker import validate_obs
from openpi.models.model import Observation

RANK, SCALE, LR = 16, 2.0, 2e-4


class LoRALinear(OriginalLoRA):
    scale = SCALE

    def forward(self, x):
        base = self.base(x)
        if not self.enabled:
            return base
        if torch.is_grad_enabled():
            a, b = self.a.to(x.dtype), self.b.to(x.dtype)
        else:
            key = (x.dtype, self.a._version, self.b._version)
            if self._inference_cast is None or self._inference_cast[0] != key:
                self._inference_cast = key, self.a.to(x.dtype), self.b.to(x.dtype)
            _, a, b = self._inference_cast
        return base + (F.linear(F.linear(x, a), b) * self.scale).to(base.dtype)


class DiagPolicy(ResidentPolicy):
    def set_arm(self, arm, seed=0):
        if arm not in ('Base', 'C', 'C+', 'D'):
            raise ValueError(arm)
        for path, layer in self.adapters.items():
            parent, _, leaf = path.rpartition('.')
            setattr(self.net.get_submodule(parent), leaf, layer.base)
        self.adapters.clear()
        self.arm = 'Base'
        if arm == 'Base':
            return
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        for path, module in list(self.net.named_modules()):
            if not isinstance(module, nn.Linear):
                continue
            expert = '.gemma_expert.model.' in path or path in ('action_in_proj', 'action_out_proj')
            projector = arm in ('C', 'C+') and '.multi_modal_projector.' in path
            visual = arm == 'C+' and any(f'.vision_tower.vision_model.encoder.layers.{i}.' in path for i in (25, 26))
            language = arm == 'D' and '.language_model.' in path
            if expert or projector or visual or language:
                parent, _, leaf = path.rpartition('.')
                layer = LoRALinear(module, generator, RANK)
                setattr(self.net.get_submodule(parent), leaf, layer)
                self.adapters[path] = layer
        assert sum('.multi_modal_projector.' in p for p in self.adapters) == int(arm != 'D')
        assert sum('.vision_tower.' in p for p in self.adapters) == (12 if arm == 'C+' else 0)
        depths = {p.split('.language_model.layers.')[1].split('.')[0] for p in self.adapters if '.language_model.layers.' in p}
        assert len(depths) == (18 if arm == 'D' else 0)
        assert {'action_in_proj', 'action_out_proj'} <= self.adapters.keys()
        self.arm = arm

    def sample(self, observation, noise, *, bypass=False):
        # Both predict() and predict_many() ultimately pass through sample().
        if self.arm == 'C+' and next(iter(self.adapters.values())).enabled:
            bypass = True
        return super().sample(observation, noise, bypass=bypass)

    def update(self, demos, anchors=(), clean_replay=(), steps=40, seed=0, success_replay=()):
        if self.arm == 'Base' or not demos or not anchors or clean_replay or steps < 1:
            raise ValueError('Diag training requires rescue and base-anchor data, with no labeled clean replay')
        device = self.device
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        rng = np.random.default_rng(seed)
        noise_gen = torch.Generator(device=device).manual_seed(int(seed))
        params = [p for layer in self.adapters.values() for p in (layer.a, layer.b)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
        pools = (demos, success_replay, anchors)
        counts = (8, 4, 4) if success_replay else (12, 0, 4)
        orders = [[], [], []]

        def draw(source):
            if not orders[source]:
                orders[source] = rng.permutation(len(pools[source])).tolist()
            return pools[source][orders[source].pop()]

        batches = [[draw(source) for source, count in enumerate(counts) for _ in range(count)] for _ in range(steps)]
        frozen = FrozenInputs(self, batches)
        losses = []
        old_impl = self.lm.config._attn_implementation
        self.lm.config._attn_implementation = 'sdpa'
        try:
            for pairs in batches:
                opt.zero_grad(set_to_none=True)
                inputs = frozen.batch(pairs)
                actions = np.zeros((16, 10, 7), dtype=np.float32)
                lengths = []
                for i, (_, chunk) in enumerate(pairs[:12]):
                    chunk = np.asarray(chunk)
                    assert chunk.ndim == 2 and 1 <= len(chunk) <= 10 and chunk.shape[1] == 7
                    actions[i, :len(chunk)] = chunk
                    lengths.append(len(chunk))
                valid = torch.arange(10, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
                endpoints = torch.zeros((16, 10, 32), dtype=torch.float32, device=device)
                normalized = (torch.as_tensor(actions[:12], device=device) - self.offset) / self.scale
                endpoints[:12, :, :7] = torch.where(valid[..., None], normalized, 0.)
                endpoints[12:] = torch.as_tensor(np.stack([pair[1] for pair in pairs[12:]]), device=device)
                eps = torch.randn(endpoints.shape, device=device, generator=noise_gen)
                t = torch.tensor(.001 + .999 * rng.beta(1.5, 1., 16), dtype=torch.float32, device=device)
                x = t[:, None, None] * eps + (1 - t[:, None, None]) * endpoints
                with torch.no_grad(), adapter_disabled(self):
                    base_prefix = frozen.prefix(tuple(v[12:] for v in inputs))
                    base_velocity = self.net.denoise_step(*base_prefix, x[12:], t[12:])
                    del base_prefix
                prefix = frozen.prefix(inputs)
                velocity = self.net.denoise_step(*prefix, x, t)
                action_loss = (velocity[:12, :, :7] - (eps - endpoints)[:12, :, :7]).square().mean(-1)
                supervised = (action_loss * valid).sum(1) / valid.sum(1)
                anchor = (velocity[12:, :, :7] - base_velocity[:, :, :7]).square().mean((1, 2))
                loss = torch.cat([supervised, anchor]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=True)
                opt.step()
                losses.append(loss.detach())
                del prefix, velocity, loss, supervised, anchor, action_loss
        finally:
            self.lm.config._attn_implementation = old_impl
            opt.zero_grad(set_to_none=True)
            for layer in self.adapters.values():
                layer._inference_cast = None
        mean = torch.stack(losses).mean().item()
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter()-start, loss=mean, steps=steps, rank=RANK, scale=SCALE, lr=LR,
                    arm=self.arm, samples_per_step=16, human_per_step=counts[0], success_replay_per_step=counts[1],
                    anchor_per_step=4, peak_bytes=torch.cuda.max_memory_allocated(),
                    reserved_peak_bytes=torch.cuda.max_memory_reserved(), unique_preprocessed=len(frozen.data),
                    student_forward_batch=16, teacher_forward_batch=4, backward_calls=steps,
                    prefix_attention_training='sdpa', timing_scope='includes input preparation and cache fill')


class FrozenInputs:
    """Cache only frozen vision activations below the first trainable block in this update."""
    @torch.no_grad()
    def __init__(self, policy, batches):
        self.policy = policy
        self.vlm = policy.net.paligemma_with_expert.paligemma.model
        self.vision = self.vlm.vision_tower.vision_model
        assert len(self.vision.encoder.layers) == 27
        self.cut = 25 if policy.arm == 'C+' else 27
        self.data = {}
        obs_list = list({id(obs): obs for batch in batches for obs, _ in batch}.values())
        for at in range(0, len(obs_list), 8):
            obs_rows = obs_list[at:at+8]
            for obs in obs_rows:
                validate_obs(obs)
            prepared = [policy.native._input_transform(jax.tree.map(lambda v: v, obs)) for obs in obs_rows]
            tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=policy.device), *prepared)
            images, masks, tokens, token_mask, state = policy.net._preprocess_observation(Observation.from_dict(tensors), train=False)
            # Right-wrist padding is invisible to every valid query in LIBERO. Drop only masked image blocks.
            assert [m.all().item() for m in masks] == [True, True, False] and not masks[2].any().item()
            pixels = torch.stack(images[:2], dim=1).flatten(0, 1)
            h = self.vision.embeddings(pixels, interpolate_pos_encoding=False)
            h = h.to(self.vision.encoder.layers[0].self_attn.q_proj.weight.dtype)
            for layer in self.vision.encoder.layers[:self.cut]:
                h = layer(h, None, output_attentions=False)[0]
            if self.cut == 27:
                h = self.vision.post_layernorm(h)
            h = h.unflatten(0, (len(obs_rows), 2))
            for i, obs in enumerate(obs_rows):
                self.data[id(obs)] = (h[i], tokens[i], token_mask[i], state[i])

    def batch(self, pairs):
        rows = [self.data[id(obs)] for obs, _ in pairs]
        images, tokens, token_mask, state = [torch.stack(col) for col in zip(*rows, strict=True)]
        # Token padding is right-aligned in the native tokenizer. Keep valid positions even if internals change.
        active = torch.where(token_mask.any(dim=0))[0]
        end = min(tokens.shape[1], math.ceil((active[-1].item()+1)/8)*8)
        return images, tokens[:, :end], token_mask[:, :end], state

    def prefix(self, inputs):
        images, tokens, token_mask, state = inputs
        h = images.flatten(0, 1)
        if self.cut < 27:
            for layer in self.vision.encoder.layers[self.cut:]:
                h = layer(h, None, output_attentions=False)[0]
            h = self.vision.post_layernorm(h)
        vision = self.vlm.multi_modal_projector(h).reshape(len(state), -1, self.policy.lm.config.hidden_size)
        text_emb = self.policy.net.paligemma_with_expert.embed_language_tokens(tokens)
        text_emb = text_emb * math.sqrt(text_emb.shape[-1])
        embeds = torch.cat([vision, text_emb], dim=1)
        image_mask = torch.ones(vision.shape[:2], dtype=torch.bool, device=vision.device)
        mask = torch.cat([image_mask, token_mask], dim=1)
        # Every valid prefix query may attend to every valid prefix key, including future image/text tokens.
        # Masked queries are never keys seen by valid queries or by the action suffix.
        attn = mask[:, None, None, :]
        lm = self.policy.lm(inputs_embeds=embeds, attention_mask=attn, position_ids=mask.cumsum(1)-1,
                            past_key_values=None, use_cache=True, adarms_cond=None, output_hidden_states=False)
        return state, mask, lm.past_key_values


def unit_check(policy, anchors, output_path):
    from guard_adapt.clean_pools import clean_examples
    path = Path(output_path)
    report = dict(status='RUNNING', pid=os.getpid(), gpu=torch.cuda.get_device_name(), drift={}, timings={},
                  latency_target_seconds=25, training_proxy='clean dev_train actions; no OOD replay in unit check')
    def persist():
        staged = path.with_suffix('.tmp')
        with staged.open('w') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staged, path)
    persist()
    rows = clean_examples(64)
    held, train = [row[0] for row in rows[:4]], rows[4:]
    seeds = [260+i for i in range(len(held))]
    def monitored():
        full_layer = []
        def capture(module, args):
            if not any(layer.enabled for layer in policy.adapters.values()):
                full_layer.append(args[0].detach().cpu())
        handle = policy.lm.layers[15].register_forward_pre_hook(capture)
        try:
            results = policy.predict_many(held, seeds)
        finally:
            handle.remove()
        assert len(full_layer) == 1
        return full_layer[0], np.stack([z for _, z in results]), np.stack([a for a, _ in results])
    try:
        policy.set_arm('Base')
        raw0, z0, a0 = monitored()
        for arm in ('C', 'C+'):
            policy.set_arm(arm, seed=31415)
            stats = policy.update(train, anchors=anchors, steps=5, seed=908)
            raw, z, a = monitored()
            raw_delta = (raw0.float()-raw.float()).abs().max().item()
            z_delta = float(np.max(np.abs(z0-z)))
            a_delta = float(np.max(np.abs(a0-a)))
            report['drift'][arm] = dict(monitor_max_abs=z_delta, raw_hidden_state_15_max_abs=raw_delta,
                                       adapted_action_max_abs=a_delta, observations=len(held), steps=5, update=stats)
            persist()
            assert raw_delta == z_delta == 0.0 and a_delta > 0 and math.isfinite(stats['loss']), (arm, raw_delta, z_delta, a_delta)
        for arm in ('C', 'C+'):
            policy.set_arm(arm, seed=31415)
            stats = policy.update(train, anchors=anchors, steps=40, seed=909)
            assert stats['peak_bytes'] > 0 and math.isfinite(stats['loss'])
            stats['latency_target_met'] = stats['seconds'] <= 25
            report['timings'][arm] = stats
            persist()
        report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', error=repr(exc))
        raise
    finally:
        policy.set_arm('Base')
        persist()
    return report
