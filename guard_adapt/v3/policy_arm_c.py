"""Cached SigLIP policy and independently selectable frozen prefix monitor."""
from __future__ import annotations

from dataclasses import dataclass
import math

from guard_adapt import runtime

# model.py calls configure_runtime() on import, including in standalone pytest.
runtime.OUTPUT = runtime.ROOT / 'outputs/guard_adapt_v3/overnight_p1_p2a'
runtime.RUNTIME = runtime.OUTPUT / 'runtime'
from guard_adapt.model import ResidentPolicy, adapter_disabled
from outputs.guard_adapt_diag_e.model_e import EPolicy
from libero_probe.policy_worker import masked_mean
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
import jax
import numpy as np
import torch
from transformers.models.gemma.modeling_gemma import create_causal_mask


@dataclass
class VisionPrefix:
    images: tuple
    language: torch.Tensor
    mask: torch.Tensor
    attention: torch.Tensor
    positions: torch.Tensor
    state: torch.Tensor


class V3Policy(EPolicy):
    bypass = False
    monitor_stride = 5

    def set_arm(self, arm, seed=0, *, bypass=None, monitor_stride=5):
        if monitor_stride not in (5, 10):
            raise ValueError('monitor_stride must be 5 or 10 environment steps')
        if arm in ('A', 'B'):
            from guard_adapt.lora_pi05 import set_arm
            set_arm(self, arm, seed)
        else:
            super().set_arm(arm, seed)
        self.bypass = arm in ('C', 'C+', 'E') if bypass is None else bool(bypass)
        self.monitor_stride = monitor_stride

    @torch.no_grad()
    def encode_frozen_vision(self, obs):
        """Run the same tower once per original camera tensor; preserve masked tokens."""
        images, masks, tokens, token_mask, state = self.net._preprocess_observation(obs, train=False)
        core = self.net.paligemma_with_expert
        tower = core.paligemma.model.vision_tower
        assert len(tower.vision_model.encoder.layers) == 27
        visual = tuple(tower(image).last_hidden_state for image in images)
        language = core.embed_language_tokens(tokens)
        language = language * math.sqrt(language.shape[-1])
        image_masks = [m[:, None].expand(*h.shape[:2]) for m, h in zip(masks, visual, strict=True)]
        mask = torch.cat([*image_masks, token_mask], dim=1)
        attention = self.net._prepare_attention_masks_4d(make_att_2d_masks(mask, torch.zeros_like(mask)))
        return VisionPrefix(visual, language, mask, attention, mask.cumsum(1) - 1, state)

    def _monitor_layers(self, embeds, attention, positions):
        # Reproduce the checkpoint's patched GemmaModel.forward up to the *input*
        # of zero-indexed layer 15. There is no final norm at this boundary.
        lm = self.lm
        indices = torch.arange(embeds.shape[1], device=embeds.device)
        causal = create_causal_mask(config=lm.config, input_embeds=embeds, attention_mask=attention,
                                    cache_position=indices, past_key_values=None, position_ids=positions)
        if lm.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            embeds = embeds.to(torch.bfloat16)
        rotary = lm.rotary_emb(embeds, positions)
        for layer in lm.layers[:15]:
            embeds = layer(embeds, attention_mask=causal, position_ids=positions, past_key_value=None,
                           output_attentions=False, use_cache=False, cache_position=indices,
                           position_embeddings=rotary, adarms_cond=None)[0]
        return embeds

    def run_lm_from_vision(self, h_vis, *, stop_layer=None, use_cache=True, tap=False):
        projector = self.net.paligemma_with_expert.paligemma.model.multi_modal_projector
        inputs = torch.cat([*(projector(h) for h in h_vis.images), h_vis.language], dim=1)
        if stop_layer is not None:
            if (stop_layer, use_cache) != (15, False):
                raise ValueError('The monitor uses stop_layer=15 and use_cache=False')
            return self._monitor_layers(inputs, h_vis.attention, h_vis.positions)
        return self.lm(inputs_embeds=inputs, attention_mask=h_vis.attention, position_ids=h_vis.positions,
                       past_key_values=None, use_cache=use_cache, adarms_cond=None, output_hidden_states=tap)

    def sample(self, observation, noise, *, bypass=None, monitor=True):
        if bypass is None:
            bypass = self.bypass
        shared = self.encode_frozen_vision(observation)
        result = self.run_lm_from_vision(shared, tap=monitor and not bypass)
        z = None
        if monitor and not bypass:
            z = masked_mean(result.hidden_states[15], shared.mask)
        cache = result.past_key_values
        del result
        if monitor and bypass:
            with adapter_disabled(self):
                # C+ alone adapts two vision layers; its frozen representation differs.
                frozen = self.encode_frozen_vision(observation) if self.arm == 'C+' else shared
                h15 = self.run_lm_from_vision(frozen, stop_layer=15, use_cache=False)
                z = masked_mean(h15, frozen.mask)
        x = noise
        dt = torch.tensor(-0.1, device=self.device)
        t = torch.ones(x.shape[0], device=self.device)
        for _ in range(10):
            x = x + dt * self.net.denoise_step(shared.state, shared.mask, cache, x, t)
            t = t + dt
        return x, z

    def monitor_due(self, step):
        if step is None:
            if self.monitor_stride != 5:
                raise ValueError('Stride-10 inference requires the episode-local environment step')
            return True
        if step < 0 or step % 5:
            raise ValueError('Expected a nonnegative five-step replan tick')
        return step % self.monitor_stride == 0

    @torch.no_grad()
    def _infer(self, observations, seeds, *, bypass, monitor):
        if not observations or len(observations) != len(seeds):
            raise ValueError('One seed required for each observation')
        prepared = [self.prepare(o) for o in observations]
        batch = jax.tree.map(lambda *xs: torch.cat(xs, dim=0), *prepared) if len(prepared) > 1 else prepared[0]
        noise = torch.cat([self._noise(s) for s in seeds], dim=0)
        raw, z = self.sample(batch, noise, bypass=bypass, monitor=monitor)
        features = [None] * len(seeds) if z is None else z.float().cpu().numpy()
        return [(self.native._output_transform({'state': state, 'actions': action})['actions'].astype(np.float32), f)
                for state, action, f in zip(batch.state.cpu().numpy(), raw.cpu().numpy(), features, strict=True)]

    def predict_many(self, observations, seeds, *, step=None, monitor=None):
        return self._infer(observations, seeds, bypass=self.bypass,
                           monitor=self.monitor_due(step) if monitor is None else monitor)

    predict_batch = predict_many

    def predict(self, obs, seed=None, *, step=None, monitor=None):
        return self.predict_many([obs], [seed], step=step, monitor=monitor)[0]

    def predict_base(self, obs, seed=None):
        with adapter_disabled(self):
            return self._infer([obs], [seed], bypass=False, monitor=True)[0]

    def export_adapters(self):
        return {'arm': self.arm, 'layers': {name: (layer.a.detach().to('cpu', torch.bfloat16).clone(),
                                                   layer.b.detach().to('cpu', torch.bfloat16).clone())
                                            for name, layer in self.adapters.items()}}

_resident = None


def configure_v3(policy):
    global _resident
    if _resident is not None and _resident is not policy:
        raise RuntimeError('A pi05 model is already resident in this worker')
    if not isinstance(policy, V3Policy):
        policy.__class__ = V3Policy
        policy.bypass = policy.arm in ('C', 'C+', 'E')
        policy.monitor_stride = 5
    _resident = policy
    return policy


def get_resident():
    if _resident is None:
        return configure_v3(V3Policy())
    return _resident
