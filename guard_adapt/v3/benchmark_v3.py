"""Five paired, synchronized wall-clock measurements on one resident GPU model."""
from contextlib import contextmanager
from functools import lru_cache
import gc
import io
import json
import os
from pathlib import Path
import pickle
import signal
import statistics
import subprocess
import time

from guard_adapt.v3.policy_arm_c import ResidentPolicy
from guard_adapt.v3.inventory_v3 import OUT, ROOT, write
from guard_adapt.v3.seal_v3 import install
import torch


@lru_cache(maxsize=1)
def fixture_data():
    seal = install()
    from guard_adapt.clean_pools import clean_examples, sample_provenance
    from guard_adapt.pilot_data import read
    source = sample_provenance(100)
    for row in source:
        seal.assert_open(row['variant_id'], row['init_index'])
    payload = read(ROOT / 'outputs/guard_adapt_gate0/pilot/clean_anchor_pool.pkl.gz', True)
    assert source == payload['source'] and len(payload['anchors']) == 100
    examples = clean_examples(64)
    assert len(examples) == 64 and seal.sealed_hits == 0
    return [o for o, _ in examples[:4]], examples[4:], payload['anchors']


def train_fixture(policy, steps):
    from guard_adapt.v3.train_v3 import train_update
    _, train, anchors = fixture_data()
    return train_update(policy, train, [], anchors, [], arm=policy.arm, group='v3-invariant-unit',
                        k=1, method='VelAnc', recipe=1, steps=steps)


def other_gpu_pids():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True,
                            timeout=10, check=True)
    rows = [line.strip().split(',') for line in result.stdout.splitlines() if line.strip()]
    selected = {gpu.strip() for gpu,pid,_ in rows if int(pid) == os.getpid()}
    if len(selected) != 1:
        return [f'GPU process accounting unverified for worker {os.getpid()}']
    return [','.join(row) for row in rows if row[0].strip() in selected and int(row[1]) != os.getpid()]


@contextmanager
def deadline(seconds):
    def expired(*args):
        raise TimeoutError(f'Optional torch.compile warmup exceeded {seconds}s')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def physical(policy, obs, raw):
    return policy.native._output_transform({'state': obs.state[0].cpu().numpy(),
                                            'actions': raw[0].cpu().numpy()})['actions']


@torch.no_grad()
def physical_predict(policy, obs, seed, monitor, sample):
    prepared = policy.prepare(obs)
    noise = policy._noise(seed)
    x, z = sample(prepared, noise, monitor)
    return physical(policy, prepared, x), (z.float().cpu().numpy() if z is not None else None)


def _cycle(policy, fixture, stride, sample):
    return [physical_predict(policy, fixture[i], 260+i, (5*i) % stride == 0, sample) for i in range(2)]


def compare_cycles(reference, compiled):
    import numpy as np
    errs = [0., 0.]
    for pair_a, pair_b in zip(reference, compiled, strict=True):
        for j, (a, b) in enumerate(zip(pair_a, pair_b, strict=True)):
            if a is None:
                assert b is None
            else:
                err = float(np.max(np.abs(a-b)))
                if not np.isfinite(err):
                    raise ValueError('Nonfinite compiled prediction')
                errs[j] = max(errs[j], err)
    return {'physical_action_max_abs': errs[0], 'z_minus4_mean_max_abs': errs[1]}


def timed(policy, fixtures, stride, sample):
    rows = []
    external = set()
    for _ in range(5):
        external.update(other_gpu_pids())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        _cycle(policy, fixtures, stride, sample)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - started) * 1000 / 2
        rows.append({'ms_per_action_chunk': ms, 'amortized_ms_per_env_step': ms / 5,
                     'peak_allocated_GiB': torch.cuda.max_memory_allocated()/2**30})
        external.update(other_gpu_pids())
    ms = [r['ms_per_action_chunk'] for r in rows]
    per_step = [r['amortized_ms_per_env_step'] for r in rows]
    return {'status': 'PASS' if not external else 'WARN', 'trials': rows,
            'mean_chunk_ms': statistics.mean(ms), 'sd_chunk_ms': statistics.stdev(ms),
            'mean_amortized_step_ms': statistics.mean(per_step), 'sd_amortized_step_ms': statistics.stdev(per_step),
            'peak_allocated_GiB': max(r['peak_allocated_GiB'] for r in rows),
            'other_compute_processes_at_boundaries': sorted(external), 'idle_gpu_at_boundaries': not external}


def adapter_bytes(policy):
    tensors = [p for l in policy.adapters.values() for p in (l.a, l.b)]
    trainable = sum(p.numel() for p in policy.net.parameters() if p.requires_grad)
    assert trainable == sum(p.numel() for p in tensors)
    state = policy.export_adapters()
    assert all(t.dtype == torch.bfloat16 for pair in state['layers'].values() for t in pair)
    def serialized(state):
        buffer = io.BytesIO()
        pickle.dump(state, buffer, protocol=5)
        return buffer.tell()
    bf16 = serialized(state)
    for name, layer in policy.adapters.items():
        state['layers'][name] = tuple(p.detach().to('cpu',torch.float32).clone() for p in (layer.a,layer.b))
    return {'trainable_parameters': trainable, 'bf16_tensor_bytes': trainable*2, 'fp32_tensor_bytes': trainable*4,
            'bf16_adapter_pickle_bytes': bf16, 'fp32_adapter_pickle_bytes': serialized(state), 'pickle_protocol': 5}


def run(policy, out_dir=OUT, progress=None):
    out = Path(out_dir)/'part1_latency_vram.json'
    data = json.loads(out.read_text()) if out.exists() else {
        'status':'RUNNING','gpu':torch.cuda.get_device_name(), 'latencies': {},
        'dtype':'native checkpoint mixed / bf16', 'warmup_cycles': 1, 'logical_trials':5,
        'protocol':'two 5-action replans per trial, B=1 including prepare, transform and device synchronization; sample SD',
        'compile_scope':'full V3Policy.sample (vision, both prefix paths when applicable and ten denoising steps), torch.compile inductor; eager preprocessing',
        'compile_precision_acceptance':'physical action and feature max abs < 1e-5 on the same two fixed seeded inputs'}
    def commit(unit):
        assert install().sealed_hits == 0
        write(out,data)
        if progress:
            progress('part1_benchmark', unit=unit)
    fixtures, _, _ = fixture_data()
    try:
        for arm, variant, strides in [('Base','base',(5,)), ('C','legacy',(5,)), ('C','cached',(5,10))]:
            policy.set_arm(arm, 31415)
            bypass = arm == 'C'
            def eager(obs, noise, monitor):
                if variant == 'legacy':
                    return ResidentPolicy.sample(policy, obs, noise, bypass=True)
                return policy.sample(obs, noise, bypass=bypass, monitor=monitor)
            compiled = None
            compile_error = None
            for stride in strides:
                reference = _cycle(policy, fixtures, stride, eager)
                key = f'{variant}_eager_stride{stride}'
                if key not in data['latencies']:
                    data['latencies'][key] = timed(policy,fixtures,stride,eager)
                    commit(key)
                if variant == 'legacy':
                    continue
                key = f'{variant}_compiled_stride{stride}'
                if key in data['latencies']:
                    continue
                phase = 'warmup'
                started = time.monotonic()
                try:
                    if compile_error:
                        raise RuntimeError(f'Previous compile attempt on this arm failed: {compile_error}')
                    with deadline(180):
                        if compiled is None:
                            compiled = torch.compile(eager, backend='inductor', dynamic=False)
                        candidate = _cycle(policy, fixtures, stride, compiled)
                        torch.cuda.synchronize()
                        deltas = compare_cycles(reference, candidate)
                        if max(deltas.values()) >= 1e-5:
                            raise ValueError(f'Compiled precision tolerance exceeded: {deltas}')
                    phase = 'timing'
                    with deadline(180):
                        result = timed(policy,fixtures,stride,compiled)
                    data['latencies'][key] = {**result,'parity':deltas}
                except Exception as exc:
                    compile_error = f'{type(exc).__name__}: {exc}'
                    data['latencies'][key] = {'status':'WARN','mode':'eager_fallback','reason':compile_error[:6000],
                                              'phase':phase, 'elapsed_seconds':time.monotonic()-started,
                                              'eager_reference':f'{variant}_eager_stride{stride}'}
                    compiled = None
                    gc.collect()
                    torch.cuda.empty_cache()
                commit(key)
            if hasattr(torch, '_dynamo'):
                torch._dynamo.reset()
            compiled = None
            gc.collect()
            torch.cuda.empty_cache()
        if 'update' not in data:
            policy.set_arm('C', 31415)
            external = other_gpu_pids()
            timing = train_fixture(policy,40)
            assert timing['steps']==timing['optimizer_steps']==40 and timing['effective_batch_size']==16
            external.extend(other_gpu_pids())
            data['update'] = {**timing, **adapter_bytes(policy), 'peak_allocated_GiB':timing['peak_bytes']/2**30,
                              'other_compute_processes_at_boundaries':sorted(set(external)),
                              'idle_gpu_at_boundaries':not external}
            commit('40_step_update')
        data['status'] = 'PASS' if all(x['status']=='PASS' for x in data['latencies'].values()) and data['update']['idle_gpu_at_boundaries'] else 'WARN'
        commit('complete')
        return data
    finally:
        policy.set_arm('Base')
        gc.collect()
        torch.cuda.empty_cache()
