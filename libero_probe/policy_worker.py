"""Frozen OpenPI policy, prefix features and the instrumented reverse-ODE sampler."""
from __future__ import annotations

import dataclasses
import fcntl
from pathlib import Path
from typing import Callable

import jax
import numpy as np
import torch
from openpi.models.model import Observation
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config

OBS_KEYS = frozenset(("observation/image", "observation/wrist_image", "observation/state", "prompt"))
VALID_DIM = 7


def validate_obs(obs):
    if set(obs) != OBS_KEYS:
        raise ValueError(f"Unexpected observation schema: {sorted(set(obs) ^ OBS_KEYS)}")
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip():
        raise ValueError("A task instruction is required")
    proprio = np.asarray(obs["observation/state"])
    if proprio.shape != (8,) or not np.isfinite(proprio).all():
        raise ValueError("Expected finite 8-D proprioception")
    for key in ("observation/image", "observation/wrist_image"):
        rgb = np.asarray(obs[key])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("Expected two uint8 RGB images in HWC layout")


def masked_mean(hidden, mask):
    return (hidden.float() * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True)


class Pi05InstrumentedPolicy:
    def __init__(self, native):
        self.native = native
        self.model = native._model.eval().requires_grad_(False)
        self.device = native._pytorch_device
        if not native._is_pytorch_model or (self.model.config.action_horizon, self.model.config.action_dim) != (10, 32):
            raise ValueError("Expected the PyTorch OpenPI pi05_libero checkpoint")
        # pi05_libero postprocessing is affine in the seven action coordinates.
        states = np.zeros(32, dtype=np.float32)
        def post(value):
            actions = np.full((10, 32), value, dtype=np.float32)
            return native._output_transform({"state": states.copy(), "actions": actions})["actions"][0]
        self.offset = torch.tensor(post(0), device=self.device, dtype=torch.float32)
        self.scale = torch.tensor(post(1) - post(0), device=self.device, dtype=torch.float32)

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cuda"):
        config = get_config("pi05_libero")
        # Use the official eager backend for both native and instrumented inference.
        # Compiling the whole sampler would entangle diagnostic Python hooks with the policy.
        config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
        if not (Path(checkpoint) / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing converted model in {checkpoint}")
        # The native loader materializes CPU tensors before transferring weights.
        # Share the GPU after initialization while keeping simultaneous host loads out of RAM.
        runtime = Path(__file__).resolve().parents[1] / "outputs/libero_m0_m1_probe/runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        with (runtime / "policy_load.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return cls(create_trained_policy(config, checkpoint, pytorch_device=device))

    def infer_native(self, obs, noise=None):
        """Screen using the native sampler behind the same observation allowlist."""
        validate_obs(obs)
        return self.native.infer(obs, noise=noise)

    @torch.no_grad()
    def encode_prefix_and_sample(self, obs, noise=None, guidance_fn: Callable | None = None, num_steps=10,
                                 *, observe_step: Callable | None = None, measure_ode_latency=False):
        """Use fixed noise shaped (10,32) or (K,10,32) for K candidates at one state.

        A guidance callback receives (x0_valid, z, tau, v_valid) in ODE coordinates
        and returns a detached velocity correction shaped (K,10,7). Convert x0_valid
        to the physical action coordinates of g_psi using x0_valid*scale+offset.
        """
        validate_obs(obs)
        if not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be positive")
        data = self.native._input_transform(jax.tree.map(lambda x: x, obs))
        batched = jax.tree.map(lambda value: torch.from_numpy(np.array(value)).to(self.device)[None], data)
        observation = Observation.from_dict(batched)
        images, img_masks, tokens, lang_masks, state = self.model._preprocess_observation(observation, train=False)
        embeddings, prefix_mask, prefix_ar = self.model.embed_prefix(images, img_masks, tokens, lang_masks)
        attention = self.model._prepare_attention_masks_4d(make_att_2d_masks(prefix_mask, prefix_ar))
        lm = self.model.paligemma_with_expert.paligemma.language_model
        lm.config._attn_implementation = "eager"
        prefix = lm.forward(inputs_embeds=embeddings, attention_mask=attention,
                            position_ids=prefix_mask.cumsum(1) - 1, past_key_values=None,
                            use_cache=True, adarms_cond=None, output_hidden_states=True)
        mask = prefix_mask.bool()
        rows = torch.arange(mask.shape[0], device=self.device)
        positions = torch.arange(mask.shape[1], device=self.device)
        last = torch.where(mask, positions, -1).amax(1)
        depth = len(lm.layers)
        mid_layers = (depth // 2, depth - 3)  # One-based layer counts, prior to final norm.
        z_mean = masked_mean(prefix.last_hidden_state, mask)
        z = torch.nn.functional.normalize(z_mean, dim=-1)
        z_mid = torch.stack([masked_mean(prefix.hidden_states[i], mask) for i in mid_layers], dim=1)
        z_last = prefix.last_hidden_state[rows, last]
        cache = prefix.past_key_values
        del prefix

        if noise is None:
            x = self.model.sample_noise((1, 10, 32), self.device)
        else:
            x = torch.as_tensor(noise, device=self.device, dtype=torch.float32)
            if x.ndim == 2:
                x = x.unsqueeze(0)
        if x.ndim != 3 or tuple(x.shape[1:]) != (10, 32):
            raise ValueError(f"Unexpected noise shape {x.shape}")
        particles = x.shape[0]
        if particles > 1:
            cache.batch_repeat_interleave(particles)
            prefix_mask = prefix_mask.expand(particles, -1)
            state = state.expand(particles, -1)
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=self.device)
        tau = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        if measure_ode_latency:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
        for _ in range(num_steps):
            velocity = self.model.denoise_step(state, prefix_mask, cache, x, tau.expand(particles))
            native_velocity = velocity
            if guidance_fn is not None:
                v_valid = velocity[..., :VALID_DIM]
                x0_valid = x[..., :VALID_DIM] - tau * v_valid
                with torch.enable_grad():
                    correction = guidance_fn(x0_valid.detach(), z.expand(particles, -1), tau, v_valid).detach()
                if correction.shape != v_valid.shape:
                    raise ValueError("Corrections may span only seven valid action coordinates")
                velocity = torch.cat((v_valid - correction, velocity[..., VALID_DIM:]), dim=-1)
            if observe_step is not None:
                observe_step(tau, dt, x, native_velocity, velocity)
            x = x + dt * velocity
            tau = tau + dt
        if measure_ode_latency:
            end.record()
        raw = x.float().cpu().numpy()
        decoded = self.native._output_transform({"state": data["state"], "actions": raw})["actions"]
        def stored(tensor):
            return tensor[0].to(torch.float16).cpu().numpy()
        result = {
            "actions": decoded[0] if particles == 1 else decoded,
            "z": stored(z),
            "z_mean": stored(z_mean),
            "z_last": stored(z_last),
            "z_mid_mean": stored(z_mid),
            "mid_layer_numbers": mid_layers,
            "proprio": np.array(obs["observation/state"], copy=True),
        }
        if measure_ode_latency:
            result["ode_ms"] = begin.elapsed_time(end)
        return result
