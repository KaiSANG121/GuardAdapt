"""Fixed batch-16 flow updates with paired rescue/terminal replay and optional clean supervision."""
from contextlib import ExitStack
from unittest.mock import patch
import gc
import math
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from guard_adapt.diag_lora import FrozenInputs
from guard_adapt.model import adapter_disabled
from guard_adapt.pilot_data import seed as paired_seed


def _counts(method, k, recipe, has_success):
    if method not in ('NoAnc', 'Weight-L2', 'CleanReplay-25%', 'CleanReplay-12.5%', 'VelAnc'):
        raise ValueError(method)
    anc = (6 if recipe == 2 and k > 5 else 4) if method == 'VelAnc' else 0
    clean = {'CleanReplay-25%': 4, 'CleanReplay-12.5%': 2}.get(method, 0)
    available = 16 - anc - clean
    success = int(math.floor(available / 3 + .5)) if has_success else 0
    return available - success, success, clean, anc


def _activate_recomputation(stack, model, layers):
    for i in layers:
        mlp = model.lm.layers[i].mlp
        original = mlp.forward
        def recompute(x, forward=original):
            if not torch.is_grad_enabled():
                return forward(x)
            return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)
        stack.enter_context(patch.object(mlp, "forward", recompute))


def _loss(model, frozen, pairs, endpoints, mask, x, t, eps, begin, end, n_label):
    inputs = frozen.batch(pairs[begin:end])
    n_sup = min(end, max(begin, n_label)) - begin
    if end > n_label:
        with torch.no_grad(), adapter_disabled(model):
            teacher_prefix = frozen.prefix(tuple(v[n_sup:] for v in inputs))
            teacher = model.net.denoise_step(*teacher_prefix, x[begin+n_sup:end], t[begin+n_sup:end])
    prefix = frozen.prefix(inputs)
    velocity = model.net.denoise_step(*prefix, x[begin:end], t[begin:end])
    terms = []
    if n_sup:
        v = velocity[:n_sup, :, :7]
        target = eps[begin:begin+n_sup, :, :7] - endpoints[begin:begin+n_sup, :, :7]
        valid = mask[begin:begin+n_sup]
        terms.append(((v-target).square().mean(-1) * valid).sum(1) / valid.sum(1))
    if end > n_label:
        terms.append((velocity[n_sup:, :, :7] - teacher[:, :, :7]).square().mean((1, 2)))
    return torch.cat(terms).sum() / 16.


def _train(model, pools, counts, lr, decay, seed, steps, micro, checkpoint_layers):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=model.device).manual_seed(seed)
    orders = [[] for _ in pools]
    def draw(i):
        if not orders[i]:
            orders[i] = rng.permutation(len(pools[i])).tolist()
        return pools[i][orders[i].pop()]

    batches = [[draw(i) for i, n in enumerate(counts) for _ in range(n)] for _ in range(steps)]
    # Exact historical cached batch in the normal path. The reduced-memory path
    # has the same 16 drawn examples, noise and time and a single optimizer step.
    frozen = FrozenInputs(model, batches) if micro == 16 else None
    params = [p for layer in model.adapters.values() for p in (layer.a, layer.b)]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=decay, fused=True)
    losses = []
    old_impl = model.lm.config._attn_implementation
    model.lm.config._attn_implementation = 'sdpa'
    n_label = 16-counts[-1]
    try:
        with ExitStack() as stack:
            _activate_recomputation(stack, model, checkpoint_layers)
            for pairs in batches:
                optimizer.zero_grad(set_to_none=True)
                actions = np.zeros((n_label, 10, 7), dtype=np.float32)
                lengths = []
                for i, (_, a) in enumerate(pairs[:n_label]):
                    a = np.asarray(a)
                    assert a.ndim == 2 and 1 <= len(a) <= 10 and a.shape[1] == 7 and np.isfinite(a).all()
                    actions[i, :len(a)] = a
                    lengths.append(len(a))
                mask = torch.arange(10, device=model.device)[None, :] < torch.tensor(lengths, device=model.device)[:, None]
                endpoints = torch.zeros((16, 10, 32), device=model.device)
                normalized = (torch.as_tensor(actions, device=model.device) - model.offset) / model.scale
                endpoints[:n_label, :, :7] = torch.where(mask[..., None], normalized, 0.)
                if counts[-1]:
                    endpoints[n_label:] = torch.as_tensor(np.stack([p[1] for p in pairs[n_label:]]), device=model.device)
                eps = torch.randn(endpoints.shape, device=model.device, generator=generator)
                t = torch.tensor(.001 + .999*rng.beta(1.5, 1., 16), device=model.device, dtype=torch.float32)
                x = t[:, None, None] * eps + (1-t[:, None, None])*endpoints
                total = 0.
                for begin in range(0, 16, micro):
                    end = begin + micro
                    local = frozen if frozen is not None else FrozenInputs(model, [pairs[begin:end]])
                    term = _loss(model, local, pairs, endpoints, mask, x, t, eps, begin, end, n_label)
                    term.backward()
                    total = total + term.detach()
                    del local, term
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True, foreach=True)
                optimizer.step()
                losses.append(total)
    finally:
        model.lm.config._attn_implementation = old_impl
        optimizer.zero_grad(set_to_none=True)
        for layer in model.adapters.values():
            layer._inference_cast = None
    mean = torch.stack(losses).mean().item()
    torch.cuda.synchronize()
    assert math.isfinite(mean) and sum(counts) == 16
    return dict(seconds=time.perf_counter()-start, loss=mean, steps=steps, lr=lr, weight_decay=decay,
                arm=model.arm, samples_per_step=16, human_per_step=counts[0], success_replay_per_step=counts[1],
                clean_replay_per_step=counts[2], anchor_per_step=counts[3], peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_peak_bytes=torch.cuda.max_memory_reserved(), student_forward_batch=micro,
                effective_batch_size=16, teacher_forward_batch=min(counts[3],micro), backward_calls=steps*(16//micro),
                optimizer_steps=steps, checkpointed_language_mlp_layers=list(checkpoint_layers),
                rank={str(rank):sum(l.a.shape[0]==rank for l in model.adapters.values())
                      for rank in sorted({l.a.shape[0] for l in model.adapters.values()})})


def train_update(model, demos, success, anchors, clean, *, arm, group, k, method='VelAnc', recipe=1, steps=40, replay_micro=None):
    if hasattr(model, "merging"):
        with model.merging(False):
            return _run_update(model, demos, success, anchors, clean, arm, group, k, method, recipe, steps, replay_micro)
    return _run_update(model, demos, success, anchors, clean, arm, group, k, method, recipe, steps, replay_micro)


def _run_update(model, demos, success, anchors, clean, arm, group, k, method, recipe, steps, replay_micro):
    if model.arm != arm or not demos or k < 1 or recipe not in (1, 2) or steps < 1:
        raise ValueError((model.arm, arm, len(demos), k, recipe, steps))
    counts = _counts(method,k,recipe,bool(success))
    pools = (demos, success, clean, anchors)
    assert all(pool or n == 0 for pool,n in zip(pools,counts))
    lr = 1e-4 if k > 5 else 2e-4
    decay = .1 if method == 'Weight-L2' else .01
    seed = paired_seed('diag-update', group, arm, k)
    # This transient host snapshot restores the pre-update state if OOM occurs after optimizer.step().
    backup = {p: p.detach().cpu().clone() for layer in model.adapters.values() for p in (layer.a,layer.b)}
    errors = []
    overall = time.perf_counter()
    if replay_micro is not None and replay_micro not in (1,4,16):
        raise ValueError('Invalid recorded microbatch')
    for micro in ((replay_micro,) if replay_micro is not None else (16,4,1)):
        layers = tuple(range(10)) if arm == 'E' else ()
        if micro < 16 and arm in ('D','E'):
            layers = tuple(range(len(model.lm.layers)))
        try:
            stats = _train(model,pools,counts,lr,decay,seed,steps,micro,layers)
            stats.update(method=method, recipe=recipe, k=k, oom_retries=errors,
                         wall_including_oom_retries_s=time.perf_counter()-overall)
            return stats
        except torch.OutOfMemoryError as exc:
            errors.append(dict(microbatch=micro,error=str(exc)))
            if micro == 1 or replay_micro is not None:
                raise
        gc.collect()
        torch.cuda.empty_cache()
        with torch.no_grad():
            for p, tensor in backup.items():
                p.grad = None
                p.copy_(tensor)
            for layer in model.adapters.values():
                layer._inference_cast = None
