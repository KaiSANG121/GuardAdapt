#!/usr/bin/env python3
"""Local HTTP binary inference, Layer-15 bypass monitor, and Arm C + VelAnc adaptation server."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import datetime
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import pathlib
import struct
import sys
import threading
import time
from typing import Any

import cv2
import jax
import numpy as np
import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import create_causal_mask

REAL_ROBOT_DIR = pathlib.Path(__file__).resolve().parent
GUARD_ROOT = REAL_ROBOT_DIR.parent
for _p in (str(REAL_ROBOT_DIR), str(GUARD_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nexarm_monitor as nm  # noqa: E402
import nexarm_policy  # noqa: E402
from guard_adapt.diag_lora import LoRALinear  # noqa: E402
from libero_probe.policy_worker import masked_mean  # noqa: E402
from openpi.models.model import Observation  # noqa: E402
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402

DEFAULT_CHECKPOINT = "/home/kaisang/GuardAdapt/checkpoints/pi05_nexarm_drawer_run1_final"
DEFAULT_CAL_DIR = "/home/kaisang/GuardAdapt/checkpoints/nexarm_guardadapt_cal"
DEFAULT_ADAPTER_DIR = "/home/kaisang/GuardAdapt/checkpoints/nexarm_arm_c_adapters"
DEFAULT_PROMPT = "open the drawer, pick the yellow cube, put it in, and close the drawer"

RANK = 16
SCALE = 2.0
DEFAULT_LR = 2e-4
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
    gen = torch.Generator(device=device).manual_seed(int(seed))
    for path, module in list(net.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if "layernorm.dense" in path or path.endswith(".norm.dense"):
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
    assert not any("layernorm.dense" in p or p.endswith(".norm.dense") for p in adapters)
    assert len(adapters) == 129, f"Expected 129 non-AdaRMS Arm C layers, got {len(adapters)}"
    return adapters


def reset_arm_c(adapters: dict[str, LoRALinear], seed: int = 0) -> None:
    if not adapters:
        return
    device = next(iter(adapters.values())).a.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    with torch.no_grad():
        for layer in adapters.values():
            nn.init.kaiming_uniform_(layer.a, a=math.sqrt(5), generator=gen)
            layer.b.zero_()
            layer.a.grad = None
            layer.b.grad = None
            layer._inference_cast = None


def monitor_layers_15(lm, embeds: torch.Tensor, attention: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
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


def _finite_or_none(val: float) -> float | None:
    return None if (math.isnan(val) or math.isinf(val)) else float(val)


def _sanitize_monitor_dict(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    for k in ("threshold", "pca_threshold"):
        if k in out and isinstance(out[k], float):
            out[k] = _finite_or_none(out[k])
    return out


class PolicyEngine:
    def __init__(
        self,
        checkpoint_dir: str,
        prompt: str,
        device: str,
        num_steps: int,
        cal_dir: str = DEFAULT_CAL_DIR,
        adapter_save_dir: str = DEFAULT_ADAPTER_DIR,
    ) -> None:
        self.checkpoint_dir = str(checkpoint_dir)
        self.cal_dir = pathlib.Path(cal_dir) if cal_dir else None
        self.adapter_save_dir = pathlib.Path(adapter_save_dir)
        self.default_prompt = prompt
        self.device = device
        self.num_steps = int(num_steps) if num_steps else 10
        self.lock = threading.Lock()
        self.infer_count = 0
        self.update_count = 0
        self.adapting = False
        self.adapter_enabled = True
        self.rescue_dirs: list[str] = []
        self.rescue_cache: dict[tuple[str, int], dict[str, torch.Tensor]] = {}

        cfg = nexarm_policy.build_nexarm_infer_config(exp_name="run1_final", pytorch_compile_mode=None)
        sample_kwargs = {"num_steps": int(self.num_steps)}
        t0 = time.perf_counter()
        self.policy = _policy_config.create_trained_policy(
            cfg,
            pathlib.Path(self.checkpoint_dir),
            default_prompt=self.default_prompt,
            sample_kwargs=sample_kwargs,
            pytorch_device=self.device,
        )
        self.net = self.policy._model
        self.net.eval()
        orig_pre = self.net._preprocess_observation
        self.net._preprocess_observation = lambda observation, *, train=False: orig_pre(observation, train=False)

        self.vlm = self.net.paligemma_with_expert.paligemma.model
        self.lm = self.net.paligemma_with_expert.paligemma.language_model
        self.lm.config._attn_implementation = "eager"
        self.vision_tower = self.vlm.vision_tower
        self.vision_model = self.vision_tower.vision_model
        self.projector = self.vlm.multi_modal_projector
        self.proj_in_dtype = next(self.projector.parameters()).dtype
        self.vision_enc_dtype = self.vision_model.encoder.layers[0].self_attn.q_proj.weight.dtype

        self.adapters = inject_arm_c(self.net, seed=0)
        trainable_params = sum(p.numel() for layer in self.adapters.values() for p in (layer.a, layer.b))

        self._orig_base_weights: dict[str, torch.Tensor] = {
            k: layer.base.weight.detach().cpu().clone() for k, layer in self.adapters.items()
        }
        self._adapter_locs: dict[str, tuple[nn.Module, str]] = {}
        for k in self.adapters:
            parent_path, _, leaf = k.rpartition(".")
            parent_mod = self.net.get_submodule(parent_path) if parent_path else self.net
            self._adapter_locs[k] = (parent_mod, leaf)
        self._projector_key: str = next(k for k in self.adapters if ".multi_modal_projector." in k)
        self._orig_projector_weight_gpu: torch.Tensor = (
            self.adapters[self._projector_key].base.weight.detach().clone()
        )
        self._merged_projector_weight_gpu: torch.Tensor | None = None
        self.merge_for_inference: bool = True
        self._weight_mode: str = "unmerged"

        self.monitor_cfg: dict[str, Any] | None = None
        self.monitor: nm.NexArmMonitor | None = None
        self.velanc_pool: dict[str, Any] | None = None
        if self.cal_dir is not None and self.cal_dir.exists():
            cfg_path = self.cal_dir / "monitor_config.json"
            pool_path = self.cal_dir / "velanc_anchor_pool.pt"
            if cfg_path.exists():
                self.monitor_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                self.monitor = nm.NexArmMonitor.from_dir(self.cal_dir)
            if pool_path.exists():
                self.velanc_pool = torch.load(pool_path, map_location="cpu", weights_only=False)

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        load_s = time.perf_counter() - t0

        self.sync_inference_weights(force_remerge=True)

        # Warmup both standard inference and Layer-15 bypass monitor path.
        dummy_obs = {
            "observation/image": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((480, 640, 3), dtype=np.uint8),
            "observation/state": np.array([2033.0, 1558.0, 1508.0, 1673.0, 2030.0, 1416.0], dtype=np.float32),
            "prompt": self.default_prompt,
        }
        _ = self.policy.infer(dummy_obs)
        if self.monitor is not None:
            _ = self._infer_with_bypass_monitor(dummy_obs, state_raw=dummy_obs["observation/state"])
            self.monitor.reset_episode()
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

        print(
            f"[server] Loaded {self.checkpoint_dir} on {self.device} in {load_s:.2f}s "
            f"(ArmC={len(self.adapters)} layers / {trainable_params:,} params, "
            f"monitor={self.monitor.metric_name if self.monitor else None}, "
            f"velanc_pool={int(self.velanc_pool['endpoints'].shape[0]) if self.velanc_pool else 0}, "
            f"vram={self.vram_allocated_gib():.2f} GiB, warmup done)",
            flush=True,
        )

    def vram_allocated_gib(self) -> float:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return float(torch.cuda.memory_allocated() / (1024 ** 3))
        return 0.0

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "checkpoint": self.checkpoint_dir,
            "device": self.device,
            "action_horizon": HORIZON,
            "default_prompt": self.default_prompt,
            "infer_count": self.infer_count,
            "vram_allocated_gib": round(self.vram_allocated_gib(), 3),
            "guardadapt_enabled": self.monitor is not None and self.velanc_pool is not None,
            "adapter_enabled": self.adapter_enabled,
            "merge_for_inference": self.merge_for_inference,
            "weight_mode": self._weight_mode,
            "adapters_merged": self._weight_mode == "merged",
            "update_count": self.update_count,
            "adapting": self.adapting,
            "rescue_dirs_count": len(self.rescue_dirs),
            "velanc_pool_size": int(self.velanc_pool["endpoints"].shape[0]) if self.velanc_pool is not None else 0,
            "monitor_metric": self.monitor.metric_name if self.monitor is not None else None,
            "monitor_alpha": self.monitor.alpha if self.monitor is not None else None,
            "monitor_threshold": _finite_or_none(self.monitor.threshold) if self.monitor is not None else None,
            "pca_threshold": _finite_or_none(self.monitor.pca_threshold) if self.monitor is not None else None,
        }

    def _install_base_modules(self) -> None:
        for k, (parent, leaf) in self._adapter_locs.items():
            setattr(parent, leaf, self.adapters[k].base)

    def _install_lora_modules(self) -> None:
        for k, (parent, leaf) in self._adapter_locs.items():
            setattr(parent, leaf, self.adapters[k])

    def _restore_orig_base_weights(self) -> None:
        with torch.no_grad():
            for k, layer in self.adapters.items():
                w = layer.base.weight
                w.data.copy_(self._orig_base_weights[k].to(device=w.device, dtype=w.dtype))

    def unmerge_for_training(self) -> None:
        self._restore_orig_base_weights()
        self._install_lora_modules()
        for layer in self.adapters.values():
            layer.enabled = True
            layer._inference_cast = None
        self._merged_projector_weight_gpu = None
        self._weight_mode = "unmerged"

    def sync_inference_weights(self, *, force_remerge: bool = False) -> None:
        if not self.adapter_enabled:
            if self._weight_mode != "base_only" or force_remerge:
                self._restore_orig_base_weights()
                self._install_base_modules()
                self._merged_projector_weight_gpu = None
                self._weight_mode = "base_only"
        elif self.merge_for_inference:
            if self._weight_mode != "merged" or force_remerge:
                with torch.no_grad():
                    for k, layer in self.adapters.items():
                        w = layer.base.weight
                        orig_f32 = self._orig_base_weights[k].to(device=w.device, dtype=torch.float32)
                        delta = torch.matmul(layer.b.detach().float(), layer.a.detach().float()) * float(layer.scale)
                        w.data.copy_((orig_f32 + delta).to(dtype=w.dtype))
                self._install_base_modules()
                self._merged_projector_weight_gpu = (
                    self.adapters[self._projector_key].base.weight.detach().clone()
                )
                self._weight_mode = "merged"
        else:
            if self._weight_mode != "unmerged" or force_remerge:
                self.unmerge_for_training()

    @contextmanager
    def _base_projector_only(self):
        if self._weight_mode == "merged":
            assert self._merged_projector_weight_gpu is not None
            proj_w = self.adapters[self._projector_key].base.weight
            proj_w.data.copy_(self._orig_projector_weight_gpu)
            try:
                yield
            finally:
                proj_w.data.copy_(self._merged_projector_weight_gpu)
        elif self._weight_mode == "base_only":
            yield
        else:
            with adapter_disabled(self.adapters):
                yield

    def set_adapter_enabled(self, enabled: bool) -> None:
        self.adapter_enabled = bool(enabled)
        for layer in self.adapters.values():
            layer.enabled = self.adapter_enabled
            layer._inference_cast = None
        self.sync_inference_weights()

    def save_adapters(self, path: pathlib.Path, meta: dict[str, Any] | None = None) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "adapters": {
                k: {"a": layer.a.detach().cpu(), "b": layer.b.detach().cpu(), "scale": layer.scale}
                for k, layer in self.adapters.items()
            },
            "rank": RANK,
            "scale": SCALE,
            "update_count": self.update_count,
            "meta": meta or {},
        }
        torch.save(payload, path)
        return path

    def load_adapters(self, path: pathlib.Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_map = ckpt["adapters"] if "adapters" in ckpt else ckpt
        with torch.no_grad():
            for k, layer in self.adapters.items():
                if k not in state_map:
                    raise KeyError(f"Adapter key {k} missing in {path}")
                layer.a.copy_(state_map[k]["a"].to(device=self.device, dtype=layer.a.dtype))
                layer.b.copy_(state_map[k]["b"].to(device=self.device, dtype=layer.b.dtype))
                layer._inference_cast = None
        self.update_count = int(ckpt.get("update_count", self.update_count))
        self.sync_inference_weights(force_remerge=True)

    @torch.no_grad()
    def _infer_with_bypass_monitor(self, obs: dict[str, Any], *, state_raw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        device = torch.device(self.device)
        prepared = self.policy._input_transform(jax.tree.map(lambda x: x, obs))
        tensors = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(device)[None, ...], prepared)
        batch = Observation.from_dict(tensors)
        images, masks, tokens, token_mask, state_t = self.net._preprocess_observation(batch, train=False)

        visual = tuple(self.vision_tower(img).last_hidden_state for img in images)
        language = self.net.paligemma_with_expert.embed_language_tokens(tokens) * math.sqrt(self.lm.config.hidden_size)
        image_masks = [m[:, None].expand(*h.shape[:2]) for m, h in zip(masks, visual, strict=True)]
        mask = torch.cat([*image_masks, token_mask], dim=1)
        attention = self.net._prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask)))
        positions = mask.cumsum(1) - 1
        self.lm.config._attn_implementation = "eager"

        policy_ctx = (
            nullcontext()
            if (self._weight_mode != "unmerged" or self.adapter_enabled)
            else adapter_disabled(self.adapters)
        )
        with policy_ctx:
            inputs = torch.cat([*(self.projector(h) for h in visual), language], dim=1)
            cache = self.lm(
                inputs_embeds=inputs,
                attention_mask=attention,
                position_ids=positions,
                past_key_values=None,
                use_cache=True,
                adarms_cond=None,
                output_hidden_states=False,
            ).past_key_values

        with self._base_projector_only():
            mon_inputs = torch.cat([*(self.projector(h) for h in visual), language], dim=1)
            h15 = monitor_layers_15(self.lm, mon_inputs, attention, positions)
            z = masked_mean(h15, mask)[0].detach().float().cpu().numpy()

        mon_status = self.monitor.step(z, state=state_raw)

        with policy_ctx:
            actions_shape = (1, self.net.config.action_horizon, self.net.config.action_dim)
            x = self.net.sample_noise(actions_shape, device)
            dt = torch.tensor(-1.0 / float(self.num_steps), dtype=torch.float32, device=device)
            t = torch.tensor(1.0, dtype=torch.float32, device=device)
            while t >= -dt / 2:
                x = x + dt * self.net.denoise_step(state_t, mask, cache, x, t.expand(1))
                t = t + dt

        out = self.policy._output_transform(
            {
                "state": tensors["state"][0].detach().cpu().numpy(),
                "actions": x[0].detach().cpu().numpy(),
            }
        )
        return np.asarray(out["actions"], dtype=np.float32), _sanitize_monitor_dict(mon_status)

    def infer_binary(self, payload: bytes) -> dict[str, Any]:
        t_start = time.perf_counter()
        if len(payload) < 4:
            raise ValueError("Payload too short (<4 bytes)")
        (hdr_len,) = struct.unpack(">I", payload[:4])
        if 4 + hdr_len > len(payload):
            raise ValueError(f"Invalid header length {hdr_len} for payload size {len(payload)}")
        hdr = json.loads(payload[4 : 4 + hdr_len].decode("utf-8"))

        front_shape = tuple(int(x) for x in hdr["front_shape"])
        wrist_shape = tuple(int(x) for x in hdr["wrist_shape"])
        front_n = int(np.prod(front_shape))
        wrist_n = int(np.prod(wrist_shape))
        offset = 4 + hdr_len
        if offset + front_n + wrist_n != len(payload):
            raise ValueError(
                f"Binary body size mismatch: expected {offset + front_n + wrist_n}, got {len(payload)}"
            )

        front_rgb = np.frombuffer(payload, dtype=np.uint8, count=front_n, offset=offset).reshape(front_shape).copy()
        wrist_rgb = (
            np.frombuffer(payload, dtype=np.uint8, count=wrist_n, offset=offset + front_n).reshape(wrist_shape).copy()
        )
        state = np.asarray(hdr["state"], dtype=np.float32)
        if state.shape != (6,):
            raise ValueError(f"Expected state shape (6,), got {state.shape}")
        prompt = str(hdr.get("prompt") or self.default_prompt)
        use_monitor = bool(hdr.get("use_monitor", False)) and (self.monitor is not None)

        obs = {
            "observation/image": front_rgb,
            "observation/wrist_image": wrist_rgb,
            "observation/state": state,
            "prompt": prompt,
        }

        mon_status: dict[str, Any] | None = None
        with self.lock:
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            if use_monitor:
                actions, mon_status = self._infer_with_bypass_monitor(obs, state_raw=state)
            else:
                ctx = (
                    nullcontext()
                    if (self._weight_mode != "unmerged" or self.adapter_enabled)
                    else adapter_disabled(self.adapters)
                )
                with ctx:
                    out = self.policy.infer(obs)
                actions = np.asarray(out["actions"], dtype=np.float32)
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
            self.infer_count += 1

        if not np.isfinite(actions).all():
            raise RuntimeError("Model produced non-finite actions")
        server_total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "actions": actions.tolist(),
            "infer_ms": round(infer_ms, 2),
            "server_total_ms": round(server_total_ms, 2),
            "monitor": mon_status,
            "adapter_enabled": self.adapter_enabled,
            "update_count": self.update_count,
        }

    def reset_monitor(self, *, metric: str = "", alpha: float | None = None, use_aci: bool | None = None) -> dict[str, Any]:
        if self.monitor is None or self.monitor_cfg is None:
            raise RuntimeError("Monitor not loaded on server (missing monitor_config.json)")
        with self.lock:
            metric_name = metric.strip() if metric else self.monitor.metric_name
            refs = self.monitor_cfg["references"]
            if metric_name not in refs:
                raise ValueError(f"Unknown metric {metric_name!r}; available={list(refs.keys())}")
            new_alpha = float(alpha) if alpha is not None else self.monitor.alpha
            self.monitor.reconfigure(
                metric_name=metric_name,
                alpha=new_alpha,
                sorted_ref=refs[metric_name],
                pca_ref=refs.get("bridge_pca_mean"),
                use_aci=use_aci,
            )
            return {
                "status": "ok",
                "metric": self.monitor.metric_name,
                "alpha": self.monitor.alpha,
                "threshold": _finite_or_none(self.monitor.threshold),
                "pca_threshold": _finite_or_none(self.monitor.pca_threshold),
            }

    def end_monitor_episode(self) -> dict[str, Any]:
        if self.monitor is None:
            raise RuntimeError("Monitor not loaded on server")
        with self.lock:
            scores = self.monitor.channels.episode_scores()
            self.monitor.end_episode(scores.get(self.monitor.metric_name))
            return {"status": "ok", "scores": scores}

    def set_adapter_mode(
        self,
        *,
        enabled: bool | None = None,
        reset: bool = False,
        load_path: str | None = None,
        seed: int = 0,
        clear_rescue_dirs: bool = False,
        merge_for_inference: bool | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if reset:
                reset_arm_c(self.adapters, seed=seed)
                self.update_count = 0
                if clear_rescue_dirs:
                    self.rescue_dirs.clear()
                    self.rescue_cache.clear()
            if load_path:
                self.load_adapters(pathlib.Path(load_path))
            if enabled is not None:
                self.adapter_enabled = bool(enabled)
            if merge_for_inference is not None:
                self.merge_for_inference = bool(merge_for_inference)
            for layer in self.adapters.values():
                layer.enabled = self.adapter_enabled
                layer._inference_cast = None
            self.sync_inference_weights(force_remerge=True)
            return {
                "status": "ok",
                "adapter_enabled": self.adapter_enabled,
                "merge_for_inference": self.merge_for_inference,
                "weight_mode": self._weight_mode,
                "adapters_merged": self._weight_mode == "merged",
                "update_count": self.update_count,
                "rescue_dirs_count": len(self.rescue_dirs),
                "vram_allocated_gib": round(self.vram_allocated_gib(), 3),
            }

    def _collect_rescue_metadata(
        self,
        rescue_dirs: list[str],
        *,
        stride: int,
        min_chunk_len: int,
        include_policy_tail: bool = False,
        trim_still: bool = True,
        trim_start_steps: int = 0,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        samples: list[dict[str, Any]] = []
        trim_stats = {
            "raw_human_frames": 0,
            "kept_human_frames": 0,
            "trimmed_head": 0,
            "trimmed_tail": 0,
        }
        for d_str in rescue_dirs:
            ep_dir = pathlib.Path(d_str).resolve()
            meta_p = ep_dir / "meta.json"
            traj_p = ep_dir / "trajectory.jsonl"
            if not meta_p.exists() or not traj_p.exists():
                raise FileNotFoundError(f"Missing meta.json or trajectory.jsonl in {ep_dir}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            prompt = str(meta.get("prompt") or self.default_prompt)
            rows = [json.loads(line) for line in traj_p.read_text(encoding="utf-8").splitlines() if line.strip()]

            # Partition contiguous human segments (or all rows if explicit fallback requested)
            segments: list[list[dict[str, Any]]] = []
            cur_seg: list[dict[str, Any]] = []
            for rec in rows:
                is_human = (rec.get("control_mode") == "human") or include_policy_tail
                if is_human:
                    cur_seg.append(rec)
                elif cur_seg:
                    segments.append(cur_seg)
                    cur_seg = []
            if cur_seg:
                segments.append(cur_seg)

            for raw_seg in segments:
                raw_len = len(raw_seg)
                trim_stats["raw_human_frames"] += raw_len
                if trim_still and raw_len > 1:
                    start_cut = 0
                    # 1. Strip any leading handoff frames where rate limiting snapped the follower.
                    while start_cut < raw_len and bool(raw_seg[start_cut].get("rate_clipped", False)):
                        start_cut += 1
                    start_cut = min(raw_len, start_cut + max(0, int(trim_start_steps)))

                    sub = raw_seg[start_cut:]
                    sub_head = 0
                    sub_tail = len(sub)
                    if len(sub) > 1:
                        acts = np.asarray([r["safe_act"] for r in sub], dtype=np.float32)
                        step_deltas = np.max(np.abs(np.diff(acts, axis=0)), axis=1)
                        moving = np.where(step_deltas >= 4.0)[0]
                        if len(moving) > 0:
                            sub_head = max(0, int(moving[0]) - 2)
                            sub_tail = min(len(sub), int(moving[-1]) + 1 + 5)
                            if sub_tail < sub_head:
                                sub_tail = sub_head
                    seg = sub[sub_head:sub_tail]
                    head_cut = start_cut + sub_head
                    tail_cut = len(sub) - sub_tail
                else:
                    seg = raw_seg[max(0, int(trim_start_steps)) :]
                    head_cut = min(raw_len, max(0, int(trim_start_steps)))
                    tail_cut = 0

                trim_stats["trimmed_head"] += head_cut
                trim_stats["trimmed_tail"] += tail_cut
                trim_stats["kept_human_frames"] += len(seg)

                seg_len = len(seg)
                for k in range(0, seg_len, max(1, int(stride))):
                    valid_len = min(HORIZON, seg_len - k)
                    if valid_len < int(min_chunk_len):
                        continue
                    chunk_acts = [np.asarray(seg[k + j]["safe_act"], dtype=np.float32) for j in range(valid_len)]
                    while len(chunk_acts) < HORIZON:
                        chunk_acts.append(chunk_acts[-1])
                    act_arr = np.stack(chunk_acts, axis=0)
                    rec0 = seg[k]
                    samples.append(
                        {
                            "key": (str(ep_dir), int(rec0["step"])),
                            "front_path": str(ep_dir / rec0["front_frame"]),
                            "wrist_path": str(ep_dir / rec0["wrist_frame"]),
                            "state": np.asarray(rec0["state"], dtype=np.float32),
                            "act_arr": act_arr,
                            "prompt": prompt,
                            "valid_len": int(valid_len),
                        }
                    )
        return samples, trim_stats

    @torch.no_grad()
    def _ensure_cached_samples(
        self, meta_items: list[dict[str, Any]]
    ) -> tuple[list[dict[str, torch.Tensor]], int, int]:
        missing: list[dict[str, Any]] = []
        missing_obs: list[dict[str, Any]] = []
        missing_endpoints: list[torch.Tensor] = []
        cache_hits = 0

        for item in meta_items:
            key = item["key"]
            if key in self.rescue_cache:
                cache_hits += 1
                continue
            f_bgr = cv2.imread(item["front_path"])
            w_bgr = cv2.imread(item["wrist_path"])
            if f_bgr is None or w_bgr is None:
                raise FileNotFoundError(
                    f"Failed to read JPEG frame for key={key}: {item['front_path']} / {item['wrist_path']}"
                )
            obs = {
                "observation/image": cv2.cvtColor(f_bgr, cv2.COLOR_BGR2RGB),
                "observation/wrist_image": cv2.cvtColor(w_bgr, cv2.COLOR_BGR2RGB),
                "observation/state": item["state"],
                "prompt": item["prompt"],
                "actions": item["act_arr"],
            }
            transformed = self.policy._input_transform(jax.tree.map(lambda v: v, obs))
            endpoint = torch.as_tensor(np.asarray(transformed["actions"], dtype=np.float32))
            endpoint[:, ACTIVE_DIM:] = 0.0
            obs.pop("actions")
            missing.append(item)
            missing_obs.append(obs)
            missing_endpoints.append(endpoint)

        cache_misses = len(missing)
        if missing_obs:
            device = torch.device(self.device)
            for at in range(0, len(missing_obs), 8):
                rows = missing_obs[at : at + 8]
                prepared = [self.policy._input_transform(jax.tree.map(lambda v: v, o)) for o in rows]
                tensors = jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs), device=device), *prepared)
                batch = Observation.from_dict(tensors)
                images, masks, tokens, token_mask, state = self.net._preprocess_observation(batch, train=False)
                assert [bool(m.all().item()) for m in masks] == [True, True, False]
                pixels = torch.stack(images[:2], dim=1).flatten(0, 1)
                h = self.vision_model.embeddings(pixels, interpolate_pos_encoding=False)
                h = h.to(self.vision_enc_dtype)
                for layer in self.vision_model.encoder.layers:
                    h = layer(h, None, output_attentions=False)[0]
                h = self.vision_model.post_layernorm(h)
                vis_cpu = h.unflatten(0, (len(rows), 2)).to(torch.bfloat16).cpu()
                tok_cpu = tokens.cpu()
                tm_cpu = token_mask.cpu()
                st_cpu = state.float().cpu()
                for i in range(len(rows)):
                    global_i = at + i
                    key = missing[global_i]["key"]
                    self.rescue_cache[key] = {
                        "vision_h": vis_cpu[i],
                        "tokens": tok_cpu[i],
                        "token_mask": tm_cpu[i],
                        "state": st_cpu[i],
                        "endpoint": missing_endpoints[global_i],
                    }

        entries = [self.rescue_cache[item["key"]] for item in meta_items]
        return entries, cache_hits, cache_misses

    def _prefix_from_cached(
        self,
        images_bf16: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        device = torch.device(self.device)
        active = torch.where(token_mask.any(dim=0))[0]
        end = min(tokens.shape[1], math.ceil((active[-1].item() + 1) / 8) * 8)
        tokens_d = tokens[:, :end].to(device)
        token_mask_d = token_mask[:, :end].to(device)
        state_d = state.to(device)
        h = images_bf16.flatten(0, 1).to(device=device, dtype=self.proj_in_dtype)
        vision = self.projector(h).reshape(len(state_d), -1, self.lm.config.hidden_size)
        text_emb = self.net.paligemma_with_expert.embed_language_tokens(tokens_d)
        text_emb = text_emb * math.sqrt(text_emb.shape[-1])
        embeds = torch.cat([vision.to(text_emb.dtype), text_emb], dim=1)
        image_mask = torch.ones(vision.shape[:2], dtype=torch.bool, device=device)
        mask = torch.cat([image_mask, token_mask_d], dim=1)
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
        return state_d, mask, lm_out.past_key_values

    def adapt_online(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.velanc_pool is None:
            raise RuntimeError("VelAnc anchor pool not loaded on server")
        raw_dirs = [str(p) for p in body.get("rescue_dirs", []) if str(p).strip()]
        accumulate = bool(body.get("accumulate", True))
        steps = max(1, int(body.get("steps", 50)))
        micro = max(1, int(body.get("micro", 4)))
        stride = max(1, int(body.get("stride", 2)))
        min_chunk_len = max(1, int(body.get("min_chunk_len", 5)))
        sup_count = max(1, int(body.get("sup_count", 8)))
        anchor_count = max(1, int(body.get("anchor_count", 4)))
        anchor_weight = max(0.0, float(body.get("anchor_weight", 2.0)))
        lr = float(body.get("lr", 5e-5))
        reset_lora = bool(body.get("reset_lora", False))
        include_policy_tail = bool(body.get("include_policy_tail", False))
        trim_still = bool(body.get("trim_still", True))
        trim_start_steps = max(0, int(body.get("trim_start_steps", 0)))
        seed = int(body.get("seed", 0))
        save_tag = str(body.get("save_tag", "")).strip()

        with self.lock:
            self.adapting = True
            t0 = time.perf_counter()
            old_impl = self.lm.config._attn_implementation
            try:
                if accumulate:
                    seen = set(self.rescue_dirs)
                    for d in raw_dirs:
                        resolved = str(pathlib.Path(d).resolve())
                        if resolved not in seen:
                            self.rescue_dirs.append(resolved)
                            seen.add(resolved)
                    active_dirs = list(self.rescue_dirs)
                else:
                    active_dirs = [str(pathlib.Path(d).resolve()) for d in raw_dirs]
                    self.rescue_dirs = list(active_dirs)

                if not active_dirs:
                    raise ValueError("No rescue_dirs provided for /adapt")

                samples_meta, trim_stats = self._collect_rescue_metadata(
                    active_dirs,
                    stride=stride,
                    min_chunk_len=min_chunk_len,
                    include_policy_tail=include_policy_tail,
                    trim_still=trim_still,
                    trim_start_steps=trim_start_steps,
                )
                if not samples_meta:
                    raise ValueError(
                        f"Found 0 human rescue samples in {len(active_dirs)} dirs "
                        f"(min_chunk_len={min_chunk_len}). Check control_mode=='human' in trajectory.jsonl."
                    )
                meta_scan_s = time.perf_counter() - t0

                self.adapter_enabled = True
                self.unmerge_for_training()
                if reset_lora:
                    reset_arm_c(self.adapters, seed=seed)

                anc_pool = self.velanc_pool
                n_sup_pool = len(samples_meta)
                n_anc_pool = int(anc_pool["endpoints"].shape[0])
                total_batch = sup_count + anchor_count

                device = torch.device(self.device)
                rng = np.random.default_rng(1234 + self.update_count)
                gen = torch.Generator(device=device).manual_seed(1234 + self.update_count)

                # Pre-sample all training step indices so SigLIP runs ONLY for unique touched frames.
                batch_schedules: list[tuple[list[int], list[int]]] = []
                for _ in range(steps):
                    s_idx = rng.choice(n_sup_pool, size=sup_count, replace=(n_sup_pool < sup_count)).tolist()
                    a_idx = rng.choice(n_anc_pool, size=anchor_count, replace=(n_anc_pool < anchor_count)).tolist()
                    batch_schedules.append((s_idx, a_idx))

                needed_idxs = sorted({int(i) for s_idx, _ in batch_schedules for i in s_idx})
                t_cache0 = time.perf_counter()
                cached_entries, cache_hits, cache_misses = self._ensure_cached_samples(
                    [samples_meta[i] for i in needed_idxs]
                )
                idx_to_cache = {idx: entry for idx, entry in zip(needed_idxs, cached_entries, strict=True)}
                cache_fill_s = time.perf_counter() - t_cache0

                params = [p for layer in self.adapters.values() for p in (layer.a, layer.b)]
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY, fused=True)
                losses: list[float] = []

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t_train0 = time.perf_counter()
                self.lm.config._attn_implementation = "sdpa"
                ar_h = torch.arange(HORIZON, dtype=torch.int64)

                loss_denom = float(sup_count) + anchor_weight * float(anchor_count)
                warmup_steps = min(steps, max(2, steps // 5))

                for step_i, (s_idx, a_idx) in enumerate(batch_schedules):
                    if step_i < warmup_steps:
                        scale_lr = float(step_i + 1) / float(warmup_steps)
                    else:
                        prog = float(step_i - warmup_steps + 1) / float(max(1, steps - warmup_steps))
                        scale_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
                    for pg in opt.param_groups:
                        pg["lr"] = lr * scale_lr
                    opt.zero_grad(set_to_none=True)
                    s_entries = [idx_to_cache[int(i)] for i in s_idx]
                    s_vlen = torch.tensor([samples_meta[int(i)]["valid_len"] for i in s_idx], dtype=torch.int64)

                    b_vision = torch.cat([torch.stack([e["vision_h"] for e in s_entries]), anc_pool["vision_h"][a_idx]], dim=0)
                    b_tokens = torch.cat([torch.stack([e["tokens"] for e in s_entries]), anc_pool["tokens"][a_idx]], dim=0)
                    b_tmask = torch.cat([torch.stack([e["token_mask"] for e in s_entries]), anc_pool["token_mask"][a_idx]], dim=0)
                    b_state = torch.cat([torch.stack([e["state"] for e in s_entries]), anc_pool["state"][a_idx]], dim=0)
                    b_endpoints = torch.cat(
                        [torch.stack([e["endpoint"] for e in s_entries]), anc_pool["endpoints"][a_idx]], dim=0
                    ).to(device)
                    b_valid = (ar_h[None, :] < s_vlen[:, None]).to(device)

                    eps = torch.randn(b_endpoints.shape, device=device, generator=gen, dtype=torch.float32)
                    t = torch.tensor(0.001 + 0.999 * rng.beta(1.5, 1.0, total_batch), device=device, dtype=torch.float32)
                    x = t[:, None, None] * eps + (1.0 - t[:, None, None]) * b_endpoints

                    total_loss = 0.0
                    for begin in range(0, total_batch, micro):
                        end = min(total_batch, begin + micro)
                        n_s = max(0, min(end, sup_count) - begin)
                        n_a = end - begin - n_s

                        vis_m = b_vision[begin:end]
                        tok_m = b_tokens[begin:end]
                        tm_m = b_tmask[begin:end]
                        st_m = b_state[begin:end]

                        if n_a > 0:
                            with torch.no_grad(), adapter_disabled(self.adapters):
                                anc_prefix = self._prefix_from_cached(
                                    vis_m[n_s:], tok_m[n_s:], tm_m[n_s:], st_m[n_s:]
                                )
                                teacher = self.net.denoise_step(
                                    *anc_prefix, x[begin + n_s : end], t[begin + n_s : end]
                                )
                                del anc_prefix

                        prefix = self._prefix_from_cached(vis_m, tok_m, tm_m, st_m)
                        vel = self.net.denoise_step(*prefix, x[begin:end], t[begin:end])
                        terms = []
                        if n_s > 0:
                            target = eps[begin : begin + n_s, :, :ACTIVE_DIM] - b_endpoints[begin : begin + n_s, :, :ACTIVE_DIM]
                            step_mse = (vel[:n_s, :, :ACTIVE_DIM] - target).square().mean(-1)
                            v_m = b_valid[begin : begin + n_s]
                            terms.append((step_mse * v_m).sum(1) / v_m.sum(1).clamp(min=1))
                        if n_a > 0:
                            terms.append(
                                anchor_weight
                                * (vel[n_s:, :, :ACTIVE_DIM] - teacher[:, :, :ACTIVE_DIM]).square().mean((1, 2))
                            )

                        micro_loss = torch.cat(terms).sum() / loss_denom
                        micro_loss.backward()
                        total_loss += float(micro_loss.detach().item())
                        del prefix, vel, micro_loss

                    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=True)
                    opt.step()
                    losses.append(total_loss)

                torch.cuda.synchronize()
                train_s = time.perf_counter() - t_train0
                peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                self.update_count += 1

                self.lm.config._attn_implementation = old_impl
                self.net.zero_grad(set_to_none=True)
                for layer in self.adapters.values():
                    layer.a.grad = None
                    layer.b.grad = None
                    layer._inference_cast = None
                self.sync_inference_weights(force_remerge=True)

                total_s = meta_scan_s + cache_fill_s + train_s
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                tag = save_tag or f"upd{self.update_count:02d}_{ts}"
                saved_path = self.save_adapters(
                    self.adapter_save_dir / f"{tag}.pt",
                    meta={
                        "rescue_dirs": active_dirs,
                        "num_rescue_samples": n_sup_pool,
                        "trimmed_stats": trim_stats,
                        "steps": steps,
                        "sup_count": sup_count,
                        "anchor_count": anchor_count,
                        "anchor_weight": anchor_weight,
                        "lr": lr,
                        "loss_first_5": round(float(np.mean(losses[: min(5, len(losses))])), 6),
                        "loss_last_5": round(float(np.mean(losses[-min(5, len(losses)) :])), 6),
                    },
                )
                print(
                    f"[server] /adapt #{self.update_count} done in {total_s:.2f}s "
                    f"(dirs={len(active_dirs)}, samples={n_sup_pool}, cache={cache_hits}h/{cache_misses}m, "
                    f"trim={trim_stats['trimmed_head']}h/{trim_stats['trimmed_tail']}t, "
                    f"lr={lr:.1e}, anc_w={anchor_weight:.1f}, "
                    f"loss={losses[0]:.4f}->{losses[-1]:.4f}, peak_vram={peak_alloc_gib:.2f} GiB) -> {saved_path}",
                    flush=True,
                )
                return {
                    "status": "ok",
                    "update_count": self.update_count,
                    "adapter_enabled": self.adapter_enabled,
                    "weight_mode": self._weight_mode,
                    "adapters_merged": self._weight_mode == "merged",
                    "num_rescue_dirs": len(active_dirs),
                    "num_rescue_samples": n_sup_pool,
                    "trimmed_stats": trim_stats,
                    "steps": steps,
                    "sup_count": sup_count,
                    "anchor_count": anchor_count,
                    "anchor_weight": anchor_weight,
                    "lr": lr,
                    "meta_scan_s": round(meta_scan_s, 2),
                    "cache_fill_s": round(cache_fill_s, 2),
                    "cache_hits": int(cache_hits),
                    "cache_misses": int(cache_misses),
                    "train_s": round(train_s, 2),
                    "total_s": round(total_s, 2),
                    "loss_first_5": round(float(np.mean(losses[: min(5, len(losses))])), 6),
                    "loss_last_5": round(float(np.mean(losses[-min(5, len(losses)) :])), 6),
                    "peak_alloc_gib": round(peak_alloc_gib, 3),
                    "saved_path": str(saved_path),
                }
            finally:
                self.lm.config._attn_implementation = old_impl
                self.net.zero_grad(set_to_none=True)
                for layer in self.adapters.values():
                    layer.a.grad = None
                    layer.b.grad = None
                    layer._inference_cast = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.sync_inference_weights()
                self.adapting = False


def make_handler(engine: PolicyEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, engine.health_payload())
            else:
                self._send_json(404, {"error": f"Unknown GET path {self.path}"})

        def do_POST(self) -> None:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length) if content_length > 0 else b""
            try:
                if self.path == "/infer":
                    self._send_json(200, engine.infer_binary(raw))
                elif self.path == "/monitor/reset":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    res = engine.reset_monitor(
                        metric=str(body.get("metric", "")),
                        alpha=body.get("alpha"),
                        use_aci=body.get("use_aci"),
                    )
                    self._send_json(200, res)
                elif self.path == "/monitor/end_episode":
                    _ = json.loads(raw.decode("utf-8")) if raw else {}
                    self._send_json(200, engine.end_monitor_episode())
                elif self.path == "/adapter/mode":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    res = engine.set_adapter_mode(
                        enabled=body.get("enabled"),
                        reset=bool(body.get("reset", False)),
                        load_path=body.get("load_path"),
                        seed=int(body.get("seed", 0)),
                        clear_rescue_dirs=bool(body.get("clear_rescue_dirs", False)),
                        merge_for_inference=body.get("merge_for_inference"),
                    )
                    self._send_json(200, res)
                elif self.path == "/adapt":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    self._send_json(200, engine.adapt_online(body))
                else:
                    self._send_json(404, {"error": f"Unknown POST path {self.path}"})
            except ValueError as e:
                self._send_json(400, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:
                self._send_json(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cal-dir", default=DEFAULT_CAL_DIR)
    parser.add_argument("--adapter-save-dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=10)
    args = parser.parse_args()

    engine = PolicyEngine(
        checkpoint_dir=args.checkpoint_dir,
        prompt=args.prompt,
        device=args.device,
        num_steps=args.num_steps,
        cal_dir=args.cal_dir,
        adapter_save_dir=args.adapter_save_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    server.daemon_threads = True
    print(f"[server] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[server] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
