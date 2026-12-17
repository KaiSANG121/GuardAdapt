"""On-resident numerical diagnostic for the compact batched training prefix."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import jax
import torch
from torch.nn import functional as F

from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from guard_adapt.diag_lora import FrozenInputs
from guard_adapt.model import adapter_disabled
from guard_adapt.runtime import ROOT


def compare(reference, candidate):
    a, b = reference.float().flatten(), candidate.float().flatten()
    delta = (a-b).abs()
    return dict(max_abs=delta.max().item(), mean_abs=delta.mean().item(),
                rms=torch.linalg.vector_norm(delta).item()/delta.numel()**.5,
                relative_l2=(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(a)).item(),
                cosine=F.cosine_similarity(a, b, dim=0).item(), reference_max_abs=a.abs().max().item())


@torch.no_grad()
def verify_prefix(policy, anchors):
    assert policy.arm == 'Base'
    examples = [anchors[i] for i in range(0, 80, 5)]
    obs = jax.tree.map(lambda *xs: torch.cat(xs, dim=0), *[policy.prepare(o) for o, _ in examples])
    endpoints = torch.stack([torch.as_tensor(a, dtype=torch.float32, device=policy.device) for _,a in examples])
    gen = torch.Generator(device=policy.device).manual_seed(67251)
    eps = torch.randn(endpoints.shape, device=policy.device, generator=gen)
    t = torch.linspace(.06,.96,16,device=policy.device)
    x = t[:,None,None]*eps + (1-t[:,None,None])*endpoints
    old_impl = policy.lm.config._attn_implementation
    vlm = policy.net.paligemma_with_expert.paligemma.model
    source = inspect.getsource(type(vlm).get_image_features)
    result = dict(model_pid=os.getpid(), batch=len(examples), time_range=[.06,.96],
                  get_image_features_file=inspect.getsourcefile(type(vlm)),
                  get_image_features_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  get_image_features_source=source, arms={})
    try:
        images, image_masks, tokens, text_masks, state = policy.net._preprocess_observation(obs, train=False)
        native_embeds, native_mask, native_ar = policy.net.embed_prefix(images, image_masks, tokens, text_masks)
        policy.lm.config._attn_implementation = 'eager'
        native = policy.net.denoise_step(*policy.prefix(obs, tap=False)[0], x, t)[..., :7]
        policy.lm.config._attn_implementation = 'sdpa'
        # Torch SDPA requires a boolean or query-dtype mask. Use the native
        # full [B,1,Q,K] attention relation with all padded tokens retained.
        full_mask = make_att_2d_masks(native_mask, native_ar)[:,None,:,:]
        full_cache = policy.lm(inputs_embeds=native_embeds, attention_mask=full_mask,
                            position_ids=native_mask.cumsum(1)-1, past_key_values=None, use_cache=True,
                            adarms_cond=None, output_hidden_states=False).past_key_values
        sdpa = policy.net.denoise_step(state, native_mask, full_cache, x, t)[..., :7]
        del full_cache
        result['native_sdpa_vs_native_eager'] = compare(native, sdpa)
        for arm in ('C', 'C+'):
            policy.set_arm(arm, 44)
            frozen = FrozenInputs(policy, [examples])
            candidate_inputs = frozen.batch(examples)
            calls = []
            embedding_deltas = []
            def capture(module, args, kwargs):
                compact = kwargs['inputs_embeds']
                compact_mask = kwargs['attention_mask'][:,0,0,:]
                a = native_embeds[native_mask]
                b = compact[compact_mask]
                assert a.shape == b.shape
                embedding_deltas.append(compare(a,b))
            def count_sdpa(q,k,v,*args,**kwargs):
                calls.append((q.shape[1],q.shape[-1],float(kwargs.get('scale') or q.shape[-1]**-.5)))
                return real_sdpa(q,k,v,*args,**kwargs)
            real_sdpa = F.scaled_dot_product_attention
            hook = policy.lm.register_forward_pre_hook(capture, with_kwargs=True)
            with adapter_disabled(policy):
                try:
                    with patch.object(F,'scaled_dot_product_attention',count_sdpa):
                        prefix = frozen.prefix(candidate_inputs)
                finally:
                    hook.remove()
                candidate = policy.net.denoise_step(*prefix, x, t)[..., :7]
                del prefix
            config = policy.lm.layers[0].self_attn
            selected = [c for c in calls if c[:2] == (policy.lm.config.num_attention_heads,config.head_dim)]
            assert len(selected) == len(policy.lm.layers) and len(embedding_deltas)==1, (len(calls),len(selected))
            assert all(scale == config.scaling for _,_,scale in selected)
            result['arms'][arm] = dict(compact_valid_embeddings=embedding_deltas[0],
                                      velocity_vs_native_eager=compare(native,candidate),
                                      velocity_vs_native_sdpa=compare(sdpa,candidate),
                                      native_lm_sdpa_calls=len(selected), explicit_attention_scale=config.scaling)
    finally:
        policy.lm.config._attn_implementation = old_impl
        policy.set_arm('Base')
    path = ROOT/'outputs/guard_adapt_diag/diag_prefix_check.json'
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)
    for arm, audit in result['arms'].items():
        # A gross scaling, image-order, or attention-mask error must be investigated before adaptation.
        assert audit['compact_valid_embeddings']['relative_l2'] < .03, (arm, audit)
        assert audit['velocity_vs_native_eager']['relative_l2'] < .05, (arm, audit)
    return result
