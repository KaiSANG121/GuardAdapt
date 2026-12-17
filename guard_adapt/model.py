"""Single resident pi05 policy used by screening, invariant tests, and online adaptation."""
from __future__ import annotations

from contextlib import contextmanager
import dataclasses
from functools import lru_cache

from guard_adapt.runtime import ROOT, configure_runtime

configure_runtime()

import jax
import numpy as np
import torch
from openpi.models.model import Observation
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.policies.policy_config import create_trained_policy
from openpi.training.config import get_config
from libero_probe.policy_worker import Pi05InstrumentedPolicy, masked_mean, validate_obs


@contextmanager
def adapter_disabled(model):
    resident = model if isinstance(model, ResidentPolicy) else None
    if resident is None:
        from guard_adapt.lora_pi05 import LoRALinear
        adapters = [layer for layer in model.modules() if isinstance(layer, LoRALinear)]
    else:
        adapters = list(resident.adapters.values())
    prior = [layer.enabled for layer in adapters]
    try:
        for layer in adapters:
            layer.enabled = False
        yield
    finally:
        for layer, enabled in zip(adapters, prior, strict=True):
            layer.enabled = enabled


class ResidentPolicy:
    def __init__(self):
        config = get_config("pi05_libero")
        config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
        checkpoint = ROOT / "outputs/libero_m0_m1_probe/assets/pi05_libero_pytorch"
        native = create_trained_policy(config, checkpoint, pytorch_device="cuda")
        frozen = Pi05InstrumentedPolicy(native)
        self.native, self.net, self.device = native, frozen.model, frozen.device
        self.offset, self.scale = frozen.offset, frozen.scale
        if self.offset.shape != (7,) or not torch.all(self.scale > 0):
            raise ValueError("Invalid checkpoint action calibration")
        self.lm = self.net.paligemma_with_expert.paligemma.language_model
        assert len(self.lm.layers) == 18
        self.lm.config._attn_implementation = "eager"
        self.adapters = {}
        self.arm = "Base"
        # PI0Pytorch.forward hardcodes train=True in its preprocessing call. Force
        # the actual checkpoint's inference preprocessing for every training entry.
        preprocess = self.net._preprocess_observation
        self.net._preprocess_observation = lambda observation, *, train=False: preprocess(observation, train=False)

    def set_arm(self, arm, seed=0):
        from guard_adapt.lora_pi05 import set_arm
        set_arm(self, arm, seed)

    def prepare(self, obs):
        validate_obs(obs)
        data = self.native._input_transform(jax.tree.map(lambda x: x, obs))
        tensors = jax.tree.map(lambda v: torch.from_numpy(np.array(v)).to(self.device)[None], data)
        return Observation.from_dict(tensors)

    def prefix(self, observation, *, tap):
        images, image_masks, tokens, token_masks, state = self.net._preprocess_observation(observation, train=False)
        inputs, mask, ar = self.net.embed_prefix(images, image_masks, tokens, token_masks)
        attention = self.net._prepare_attention_masks_4d(make_att_2d_masks(mask, ar))
        result = self.lm.forward(inputs_embeds=inputs, attention_mask=attention, position_ids=mask.cumsum(1)-1,
                                 past_key_values=None, use_cache=True, adarms_cond=None, output_hidden_states=tap)
        feature = masked_mean(result.hidden_states[15], mask) if tap else None
        return (state, mask, result.past_key_values), feature

    def sample(self, observation, noise, *, bypass=False):
        (state, mask, cache), z = self.prefix(observation, tap=not bypass)
        if bypass:
            with adapter_disabled(self):
                _, z = self.prefix(observation, tap=True)
        x = noise
        dt = torch.tensor(-0.1, device=self.device)
        t = torch.ones(x.shape[0], device=self.device)
        for _ in range(10):
            x = x + dt * self.net.denoise_step(state, mask, cache, x, t)
            t = t + dt
        return x, z

    def _noise(self, seed):
        if seed is None:
            return self.net.sample_noise((1, 10, 32), self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        return torch.randn((1, 10, 32), generator=generator, device=self.device)

    @torch.no_grad()
    def _predict(self, obs, seed, bypass):
        observation = self.prepare(obs)
        raw, z = self.sample(observation, self._noise(seed), bypass=bypass)
        physical = self.native._output_transform({"state": observation.state[0].cpu().numpy(),
                                                  "actions": raw[0].cpu().numpy()})["actions"]
        return physical.astype(np.float32), z[0].float().cpu().numpy()

    def predict(self, obs, seed=None):
        return self._predict(obs, seed, bypass=self.arm == "C")

    @torch.no_grad()
    def predict_many(self, observations, seeds):
        if len(observations) != len(seeds) or not observations:
            raise ValueError("One seed required for each observation")
        prepared = [self.prepare(obs) for obs in observations]
        batch = jax.tree.map(lambda *leaves: torch.cat(leaves, dim=0), *prepared)
        noise = torch.cat([self._noise(seed) for seed in seeds], dim=0)
        raw, z = self.sample(batch, noise, bypass=self.arm == "C")
        states = batch.state.cpu().numpy()
        raws = raw.cpu().numpy()
        features = z.float().cpu().numpy()
        return [(self.native._output_transform({"state": state, "actions": action})["actions"].astype(np.float32),
                 feature) for state, action, feature in zip(states, raws, features, strict=True)]

    predict_batch = predict_many

    def predict_base(self, obs, seed=None):
        with adapter_disabled(self):
            return self._predict(obs, seed, bypass=False)

    def normalize(self, values):
        x = torch.as_tensor(values, device=self.device, dtype=torch.float32)
        if not (x.ndim == 2 and 0 < len(x) <= 10 and x.shape[1] == 7):
            raise ValueError("Expected an executed (1..10, 7) physical action chunk")
        padded = torch.zeros((1, 10, 32), dtype=torch.float32, device=self.device)
        padded[0, :len(x), :7] = (x - self.offset) / self.scale
        return padded

    @torch.no_grad()
    def make_anchor(self, obs, seed=None):
        with adapter_disabled(self):
            raw, _ = self.sample(self.prepare(obs), self._noise(seed))
        endpoint = raw[0].cpu().numpy().copy()
        endpoint[:, 7:] = 0.0
        return obs, endpoint

    def update(self, demos, anchors=(), clean_replay=(), steps=100, seed=0, success_replay=()):
        from guard_adapt.lora_pi05 import update
        return update(self, demos, anchors, clean_replay, success_replay, steps, seed)

    def export_adapters(self):
        return {"arm": self.arm, "layers": {name: (layer.a.detach().cpu().clone(), layer.b.detach().cpu().clone())
                for name, layer in self.adapters.items()}}

    @torch.no_grad()
    def import_adapters(self, state):
        self.set_arm(state["arm"])
        if self.adapters.keys() != state["layers"].keys():
            raise ValueError("Adapter checkpoint and architecture disagree")
        for name, layer in self.adapters.items():
            a, b = state["layers"][name]
            layer.a.copy_(a)
            layer.b.copy_(b)


@lru_cache(maxsize=1)
def get_model():
    return ResidentPolicy()

