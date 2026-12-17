#!/usr/bin/env python3
"""Benchmark GuardAdapt Arm C + VelAnc online update & bypass monitor on RTX 4060 Ti 16 GB."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import gc
import json
import math
import pathlib
import sys
import time
from unittest.mock import patch

import cv2
import jax
import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma.modeling_gemma import create_causal_mask

REAL_ROBOT_DIR = pathlib.Path("/home/kaisang/GuardAdapt/real_robot")
GUARD_ROOT = pathlib.Path("/home/kaisang/GuardAdapt")
for p in (str(REAL_ROBOT_DIR), str(GUARD_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nexarm_policy  # noqa: E402
from guard_adapt.diag_lora import LoRALinear  # noqa: E402
from libero_probe.policy_worker import masked_mean  # noqa: E402
from openpi.models.model import Observation  # noqa: E402
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402

RANK = 16
SCALE = 2.0
LR = 2e-4
WEIGHT_DECAY = 0.01
ACTIVE_DIM = 6
HORIZON = 20


@contextmanager
def adapter_disabled(adapters: dict[str, LoRALinear]):
    prior = [layer.enabled for layer in adapters.values()]
    try:
        for layer in adapters.values():
            layer.enabled = False
        yield
    finally:
        for layer, en in zip(adapters.values(), prior, strict=True):
            layer.enabled = en


def inject_arm_c(net: nn.Module, seed: int = 0) -> dict[str, LoRALinear]:
    net.eval().requires_grad_(False)
    adapters: dict[str, LoRALinear] = {}
    device = next(net.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    for path, module in list(net.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        expert = ".gemma_expert.model." in path or path in ("action_in_proj", "action_out_proj")
        projector = ".multi_modal_projector." in path
        if expert or projector:
            parent, _, leaf = path.rpartition(".")
            layer = LoRALinear(module, gen, RANK)
            layer.scale = SCALE
            setattr(net.get_submodule(parent), leaf, layer)
            adapters[path] = layer
    proj_cnt = sum(".multi_modal_projector." in p for p in adapters)
    assert proj_cnt == 1, f"Expected 1 projector linear, got {proj_cnt}"
    assert {"action_in_proj", "action_out_proj"} <= adapters.keys()
    assert any(".gemma_expert.model." in p for p in adapters)
    return adapters


def reset_arm_c(adapters: dict[str, LoRALinear], seed: int = 0) -> None:
    device = next(iter(adapters.values())).a.device
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for layer in adapters.values():
            nn.init.kaiming_uniform_(layer.a, a=math.sqrt(5), generator=gen)
            layer.b.zero_()
            layer.a.grad = None
            layer.b.grad = None
            layer._inference_cast = None


def read_episode_samples(ep_idx: int, count: int) -> tuple[list[tuple[dict, np.ndarray]], str]:
    ds_dir = pathlib.Path("/home/kaisang/datasets/nexarm_drawer_50_v21")
    ep_pq = ds_dir / "data" / "chunk-000" / f"episode_{ep_idx:06d}.parquet"
    front_mp4 = ds_dir / "videos" / "chunk-000" / "observation.images.front" / f"episode_{ep_idx:06d}.mp4"
    wrist_mp4 = ds_dir / "videos" / "chunk-000" / "observation.images.wrist" / f"episode_{ep_idx:06d}.mp4"
    prompt = json.loads((ds_dir / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()[0])["task"]

    table = pq.read_table(str(ep_pq))
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    max_start = len(states) - HORIZON
    indices = np.linspace(0, max_start, count, dtype=int).tolist()

    cap_f = cv2.VideoCapture(str(front_mp4))
    cap_w = cv2.VideoCapture(str(wrist_mp4))
    samples = []
    try:
        for idx in indices:
            cap_f.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            cap_w.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok_f, bgr_f = cap_f.read()
            ok_w, bgr_w = cap_w.read()
            assert ok_f and ok_w and bgr_f is not None and bgr_w is not None
            obs = {
                "observation/image": cv2.cvtColor(bgr_f, cv2.COLOR_BGR2RGB),
                "observation/wrist_image": cv2.cvtColor(bgr_w, cv2.COLOR_BGR2RGB),
                "observation/state": states[idx],
                "prompt": prompt,
            }
            samples.append((obs, actions[idx : idx + HORIZON].copy()))
    finally:
        cap_f.release()
        cap_w.release()
    return samples, prompt


def prepare_obs_batch(native_policy, obs_list: list[dict], device: torch.device) -> Observation:
    prepared = [native_policy._input_transform(jax.tree.map(lambda v: v, obs)) for obs in obs_list]
    tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=device), *prepared)
    return Observation.from_dict(tensors)


def monitor_layers_15(lm, embeds, attention, positions):
    indices = torch.arange(embeds.shape[1], device=embeds.device)
    causal = create_causal_mask(
        config=lm.config,
        input_embeds=embeds,
        attention_mask=attention,
        cache_position=indices,
        past_key_values=None,
        position_ids=positions,
    )
    if lm.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
        embeds = embeds.to(torch.bfloat16)
    rotary = lm.rotary_emb(embeds, positions)
    for layer in lm.layers[:15]:
        embeds = layer(
            embeds,
            attention_mask=causal,
            position_ids=positions,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=indices,
            position_embeddings=rotary,
            adarms_cond=None,
        )[0]
    return embeds


@torch.no_grad()
def bench_inference_and_monitor(native_policy, adapters: dict[str, LoRALinear], sample_obs: dict) -> dict:
    net = native_policy._model
    device = next(net.parameters()).device
    lm = net.paligemma_with_expert.paligemma.language_model
    tower = net.paligemma_with_expert.paligemma.model.vision_tower
    projector = net.paligemma_with_expert.paligemma.model.multi_modal_projector
    lm.config._attn_implementation = "eager"

    def run_once(with_monitor: bool) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch = prepare_obs_batch(native_policy, [sample_obs], device)
        images, masks, tokens, token_mask, state = net._preprocess_observation(batch, train=False)
        visual = tuple(tower(image).last_hidden_state for image in images)
        language = net.paligemma_with_expert.embed_language_tokens(tokens) * math.sqrt(lm.config.hidden_size)
        image_masks = [m[:, None].expand(*h.shape[:2]) for m, h in zip(masks, visual, strict=True)]
        mask = torch.cat([*image_masks, token_mask], dim=1)
        attention = net._prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask)))
        positions = mask.cumsum(1) - 1

        inputs = torch.cat([*(projector(h) for h in visual), language], dim=1)
        result = lm(
            inputs_embeds=inputs,
            attention_mask=attention,
            position_ids=positions,
            past_key_values=None,
            use_cache=True,
            adarms_cond=None,
            output_hidden_states=False,
        )
        cache = result.past_key_values
        del result

        if with_monitor:
            with adapter_disabled(adapters):
                mon_inputs = torch.cat([*(projector(h) for h in visual), language], dim=1)
                h15 = monitor_layers_15(lm, mon_inputs, attention, positions)
                _ = masked_mean(h15, mask)

        x = torch.randn((1, HORIZON, 32), device=device, dtype=torch.float32)
        dt = torch.tensor(-0.1, device=device)
        t = torch.ones((1,), device=device)
        for _ in range(10):
            x = x + dt * net.denoise_step(state, mask, cache, x, t)
            t = t + dt
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    # Warmup
    _ = run_once(True)
    torch.cuda.reset_peak_memory_stats()
    inf_only = [run_once(False) for _ in range(5)]
    peak_inf_only = torch.cuda.max_memory_allocated() / (1024 ** 3)

    torch.cuda.reset_peak_memory_stats()
    inf_mon = [run_once(True) for _ in range(5)]
    peak_inf_mon = torch.cuda.max_memory_allocated() / (1024 ** 3)

    return {
        "infer_only_mean_ms": round(float(np.mean(inf_only)), 2),
        "infer_only_peak_gib": round(peak_inf_only, 3),
        "infer_plus_bypass_monitor_mean_ms": round(float(np.mean(inf_mon)), 2),
        "bypass_monitor_overhead_ms": round(float(np.mean(inf_mon) - np.mean(inf_only)), 2),
        "infer_plus_bypass_monitor_peak_gib": round(peak_inf_mon, 3),
    }


class FrozenVisionCache:
    """Cache frozen SigLIP vision tower outputs (layers 0..26 + post_layernorm) for unique batch observations."""

    @torch.no_grad()
    def __init__(self, native_policy, obs_list: list[dict], device: torch.device) -> None:
        self.net = native_policy._model
        self.vlm = self.net.paligemma_with_expert.paligemma.model
        self.vision = self.vlm.vision_tower.vision_model
        self.lm = self.net.paligemma_with_expert.paligemma.language_model
        self.data: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for at in range(0, len(obs_list), 8):
            rows = obs_list[at : at + 8]
            batch = prepare_obs_batch(native_policy, rows, device)
            images, masks, tokens, token_mask, state = self.net._preprocess_observation(batch, train=False)
            assert [m.all().item() for m in masks] == [True, True, False]
            pixels = torch.stack(images[:2], dim=1).flatten(0, 1)
            h = self.vision.embeddings(pixels, interpolate_pos_encoding=False)
            h = h.to(self.vision.encoder.layers[0].self_attn.q_proj.weight.dtype)
            for layer in self.vision.encoder.layers:
                h = layer(h, None, output_attentions=False)[0]
            h = self.vision.post_layernorm(h)
            h = h.unflatten(0, (len(rows), 2))
            for i, obs in enumerate(rows):
                self.data[id(obs)] = (h[i], tokens[i], token_mask[i], state[i])

    def batch(self, obs_slice: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = [self.data[id(obs)] for obs in obs_slice]
        images, tokens, token_mask, state = [torch.stack(col) for col in zip(*rows, strict=True)]
        active = torch.where(token_mask.any(dim=0))[0]
        end = min(tokens.shape[1], math.ceil((active[-1].item() + 1) / 8) * 8)
        return images, tokens[:, :end], token_mask[:, :end], state

    def prefix(self, inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        images, tokens, token_mask, state = inputs
        h = images.flatten(0, 1)
        vision = self.vlm.multi_modal_projector(h).reshape(len(state), -1, self.lm.config.hidden_size)
        text_emb = self.net.paligemma_with_expert.embed_language_tokens(tokens)
        text_emb = text_emb * math.sqrt(text_emb.shape[-1])
        embeds = torch.cat([vision, text_emb], dim=1)
        image_mask = torch.ones(vision.shape[:2], dtype=torch.bool, device=vision.device)
        mask = torch.cat([image_mask, token_mask], dim=1)
        attn = mask[:, None, None, :]
        lm_out = self.lm(
            inputs_embeds=embeds,
            attention_mask=attn,
            position_ids=mask.cumsum(1) - 1,
            past_key_values=None,
            use_cache=True,
            adarms_cond=None,
            output_hidden_states=False,
        )
        return state, mask, lm_out.past_key_values


def _activate_lm_mlp_ckpt(stack: ExitStack, lm) -> None:
    for layer in lm.layers:
        mlp = layer.mlp
        orig = mlp.forward

        def recompute(x, forward=orig):
            if not torch.is_grad_enabled():
                return forward(x)
            return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)

        stack.enter_context(patch.object(mlp, "forward", recompute))


def run_arm_c_config(
    native_policy,
    adapters: dict[str, LoRALinear],
    sup_pairs: list[tuple[dict, torch.Tensor]],
    anc_pairs: list[tuple[dict, torch.Tensor]],
    *,
    micro: int,
    lm_ckpt: bool,
    steps: int = 40,
) -> dict:
    net = native_policy._model
    lm = net.paligemma_with_expert.paligemma.language_model
    device = next(net.parameters()).device
    reset_arm_c(adapters, seed=0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(1234)
    gen = torch.Generator(device=device).manual_seed(1234)
    batches = []
    for _ in range(steps):
        s_idx = rng.choice(len(sup_pairs), size=12, replace=False)
        a_idx = rng.choice(len(anc_pairs), size=4, replace=False)
        batches.append(([sup_pairs[i] for i in s_idx], [anc_pairs[i] for i in a_idx]))

    unique_obs = list({id(obs): obs for s_b, a_b in batches for obs, _ in (s_b + a_b)}.values())

    t0 = time.perf_counter()
    cache = FrozenVisionCache(native_policy, unique_obs, device)
    torch.cuda.synchronize()
    cache_fill_s = time.perf_counter() - t0

    params = [p for layer in adapters.values() for p in (layer.a, layer.b)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    losses: list[float] = []
    old_impl = lm.config._attn_implementation
    lm.config._attn_implementation = "sdpa"

    t_train0 = time.perf_counter()
    try:
        with ExitStack() as stack:
            if lm_ckpt:
                _activate_lm_mlp_ckpt(stack, lm)
            for s_b, a_b in batches:
                opt.zero_grad(set_to_none=True)
                all_obs = [p[0] for p in s_b] + [p[0] for p in a_b]
                endpoints = torch.stack([p[1] for p in s_b] + [p[1] for p in a_b], dim=0)
                eps = torch.randn(endpoints.shape, device=device, generator=gen, dtype=torch.float32)
                t = torch.tensor(0.001 + 0.999 * rng.beta(1.5, 1.0, 16), device=device, dtype=torch.float32)
                x = t[:, None, None] * eps + (1.0 - t[:, None, None]) * endpoints

                total_loss = 0.0
                for begin in range(0, 16, micro):
                    end = begin + micro
                    inputs = cache.batch(all_obs[begin:end])
                    n_sup = max(0, min(end, 12) - begin)
                    n_anc = end - begin - n_sup
                    if n_anc > 0:
                        with torch.no_grad(), adapter_disabled(adapters):
                            anc_inputs = tuple(v[n_sup:] for v in inputs)
                            anc_prefix = cache.prefix(anc_inputs)
                            teacher = net.denoise_step(*anc_prefix, x[begin + n_sup : end], t[begin + n_sup : end])
                            del anc_prefix

                    prefix = cache.prefix(inputs)
                    vel = net.denoise_step(*prefix, x[begin:end], t[begin:end])
                    terms = []
                    if n_sup > 0:
                        target = eps[begin : begin + n_sup, :, :ACTIVE_DIM] - endpoints[begin : begin + n_sup, :, :ACTIVE_DIM]
                        terms.append((vel[:n_sup, :, :ACTIVE_DIM] - target).square().mean((1, 2)))
                    if n_anc > 0:
                        terms.append((vel[n_sup:, :, :ACTIVE_DIM] - teacher[:, :, :ACTIVE_DIM]).square().mean((1, 2)))
                    micro_loss = torch.cat(terms).sum() / 16.0
                    micro_loss.backward()
                    total_loss += float(micro_loss.detach().item())
                    del prefix, vel, micro_loss

                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=True)
                opt.step()
                losses.append(total_loss)
    finally:
        lm.config._attn_implementation = old_impl
        opt.zero_grad(set_to_none=True)
        for layer in adapters.values():
            layer._inference_cast = None

    torch.cuda.synchronize()
    train_s = time.perf_counter() - t_train0
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    del cache, opt, batches
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "status": "ok",
        "micro": micro,
        "lm_ckpt": lm_ckpt,
        "steps": steps,
        "unique_cached_obs": len(unique_obs),
        "cache_fill_s": round(cache_fill_s, 2),
        "train_40_steps_s": round(train_s, 2),
        "total_s": round(cache_fill_s + train_s, 2),
        "est_20_steps_s": round(cache_fill_s + train_s * 0.5, 2),
        "peak_alloc_gib": round(peak_alloc_gib, 3),
        "peak_reserved_gib": round(peak_res_gib, 3),
        "loss_first_5": round(float(np.mean(losses[:5])), 5),
        "loss_last_5": round(float(np.mean(losses[-5:])), 5),
    }


def main() -> None:
    ckpt_dir = pathlib.Path("/home/kaisang/GuardAdapt/checkpoints/pi05_nexarm_drawer_run1_final")
    cfg = nexarm_policy.build_nexarm_infer_config(exp_name="run1_final", pytorch_compile_mode=None)
    native = _policy_config.create_trained_policy(cfg, ckpt_dir, pytorch_device="cuda")
    net = native._model
    # Match guard_adapt/model.py: ensure _preprocess_observation uses train=False
    orig_pre = net._preprocess_observation
    net._preprocess_observation = lambda observation, *, train=False: orig_pre(observation, train=False)

    adapters = inject_arm_c(net, seed=0)
    trainable_params = sum(p.numel() for layer in adapters.values() for p in (layer.a, layer.b))
    print(f"Injected Arm C: {len(adapters)} LoRALinear layers, trainable_params={trainable_params:,}")

    raw_sup, prompt = read_episode_samples(0, 32)
    raw_anc, _ = read_episode_samples(1, 32)

    # Precompute exact normalized supervised endpoints via native._input_transform and round-trip check.
    sup_pairs: list[tuple[dict, torch.Tensor]] = []
    max_rt_err = 0.0
    for obs, gt_chunk in raw_sup:
        obs_with_act = dict(obs)
        obs_with_act["actions"] = gt_chunk
        transformed = native._input_transform(jax.tree.map(lambda v: v, obs_with_act))
        ep_t = torch.as_tensor(np.asarray(transformed["actions"], dtype=np.float32), device="cuda")
        rt = native._output_transform({"state": np.asarray(transformed["state"]), "actions": ep_t.cpu().numpy()})["actions"]
        max_rt_err = max(max_rt_err, float(np.max(np.abs(rt - gt_chunk))))
        sup_pairs.append((obs, ep_t))
    print(f"Prepared 32 supervised rescue samples (norm round-trip max_err={max_rt_err:.2e})")
    assert max_rt_err < 1e-4

    # Precompute anchor base endpoints with adapter_disabled
    anc_pairs: list[tuple[dict, torch.Tensor]] = []
    with torch.no_grad(), adapter_disabled(adapters):
        for obs, _ in raw_anc:
            batch = prepare_obs_batch(native, [obs], torch.device("cuda"))
            raw_act = net.sample_actions("cuda", batch, num_steps=10)[0]
            ep_anc = raw_act.clone().to(torch.float32)
            ep_anc[:, ACTIVE_DIM:] = 0.0
            anc_pairs.append((obs, ep_anc))
    print("Prepared 32 VelAnc base anchor samples.")

    print("[1/2] Benchmarking inference vs inference + zero-drift bypass monitor...")
    inf_bench = bench_inference_and_monitor(native, adapters, raw_sup[0][0])
    print("Inference & monitor benchmark:", json.dumps(inf_bench))

    print("[2/2] Benchmarking Arm C + VelAnc (40 steps, effective batch=16)...")
    update_results = []
    for micro, lm_ckpt in [(4, False), (4, True), (8, True), (16, True)]:
        print(f"  Testing micro={micro}, lm_ckpt={lm_ckpt} ...")
        try:
            res = run_arm_c_config(native, adapters, sup_pairs, anc_pairs, micro=micro, lm_ckpt=lm_ckpt, steps=40)
        except torch.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            res = {"status": "OOM", "micro": micro, "lm_ckpt": lm_ckpt, "error": str(e)}
        print("  Result:", json.dumps(res))
        update_results.append(res)

    out_payload = {
        "gpu": torch.cuda.get_device_name(0),
        "trainable_params": trainable_params,
        "adapter_layers": len(adapters),
        "inference_and_monitor": inf_bench,
        "arm_c_velanc_updates": update_results,
    }
    out_path = pathlib.Path("/home/kaisang/GuardAdapt/outputs/bench_arm_c_4060ti.json")
    out_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full benchmark report to {out_path}")


if __name__ == "__main__":
    main()
