"""Resume the fifty registered seed-zero baseline streams after both dev locks pass."""
import fcntl
import gc
import gzip
import json
import os
import pickle
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from unittest.mock import patch

from guard_adapt.v3.phase3.phase3_seal import (
    OUT as ARCHIVE, V3, key, read, write,
)
from guard_adapt.v3.phase3.simulator import mode, registration
from .archive import digest_file, verify_manifest
from .simulator_fair import OUT, guard_writes

DEV = V3 / 'phase3_fair_dev'
FLOW = 'FlowDAgger-Fair'
TIMELY = 'TimelyDAgger-Fair'
ELAPSED = 'Elapsed-ArmC'
REPLAY = 'CleanReplay-12.5%'
METHODS = (REPLAY, 'Arm D', FLOW, TIMELY, ELAPSED)


def progress(event, **details):
    free = shutil.disk_usage(OUT).free / 1e9
    if free <= 150:
        raise OSError(f'Disk reserve reached ({free:.3f} GB)')
    disk_path = OUT / 'disk_samples.json'
    old = read(disk_path) if disk_path.is_file() else {}
    disk = dict(min_free_GB=min(free, old.get('min_free_GB', free)), latest_free_GB=free,
                observations=old.get('observations', 0) + 1, last_epoch=time.time())
    write(disk_path, disk)
    n = sum(1 for _ in (OUT / 'main').glob('*/*/seed-0/stream.json'))
    status = dict(event=event, epoch=time.time(), pid=os.getpid(), main_done=n, free_GB=free, **details)
    write(OUT / 'state.json', status)
    lines = ['# GuardAdapt Phase 3 Fair', '', 'Stage 0 已验收。历史存档含 505 局冻结评测、4 条低偏移流和 30 条 GuardAdapt 流。',
             '', f'Stage 2 已提交 {n}/50 条新流。当前事件 `{event}`。', '',
             f'磁盘剩余 {free:.2f} GB，采样最低 {disk["min_free_GB"]:.2f} GB。', '']
    lines.extend(f'- {k} = {v}' for k, v in details.items())
    write(OUT / 'PROGRESS.md', ('\n'.join(lines) + '\n').encode())
    print(json.dumps(status, ensure_ascii=False), flush=True)


def isolate_runtime():
    from guard_adapt import runtime

    original = runtime.configure_runtime

    def private_runtime():
        # policy_arm_c assigns runtime.OUTPUT during import, before model.py's initializer.
        runtime.OUTPUT, runtime.RUNTIME = OUT, OUT / 'runtime'
        return original()

    runtime.configure_runtime = private_runtime
    private_runtime()


def elapsed_deploy(model, row, threshold):
    from guard_adapt import diag_rollout, gate0a_v2

    assert threshold == 337.0 and diag_rollout.CADENCE == 5

    class ElapsedMonitor(gate0a_v2.FrozenMonitor):
        def update(self, step, probability, proprio):
            state = super().update(step, probability, proprio)
            assert step % 5 == 0
            state['alarm'] = step > threshold
            return state

    # Release uses the same progress recovery criterion and rescue budget as Arm C.
    with patch.object(gate0a_v2, 'FrozenMonitor', ElapsedMonitor):
        record, human, success = diag_rollout.deploy(model, row, noisy=False)
    assert record['first_alarm'] == (340 if record['steps'] > 340 else None)
    return record, human, success


def deploy(model, row, method, bridge, tau, locks):
    from guard_adapt.v3.baselines.online import deploy as historical_deploy
    from .timelydagger_fair import deploy as timely_deploy

    registration().require(row, 'deploy')
    with mode('deploy'):
        if method == TIMELY:
            return timely_deploy(model, row, bridge, tau, locks[TIMELY])
        if method == ELAPSED:
            return elapsed_deploy(model, row, tau)
        return historical_deploy(model, row, 'b4', bridge, None, tau)


def remove_samples(folder):
    assert (folder / 'stream.json').is_file()
    for path in folder.glob('samples-*.pkl.gz'):
        path.unlink()


def deployment(folder, idx, row, model, method, bridge, tau, locks):
    from guard_adapt.pilot_data import ident
    from guard_adapt.v3.baselines.online import store_payload

    registration().require(row, 'deploy')
    pending = folder / f'deployed-{idx:03d}.json'
    payload = folder / f'samples-{idx:03d}.pkl.gz'
    if pending.is_file():
        record = read(pending)
        assert record['instance'] == row and record['pair_seed'] == row['seed']
        registration().require(record['instance'], 'train')
        human, success = [], []
        if record.get('data'):
            assert record['data'] == payload.name and record['samples_sha256'] == digest_file(payload)
            with gzip.open(payload, 'rb') as source:
                human, success = pickle.load(source)
    else:
        record, human, success = deploy(model, row, method, bridge, tau, locks)
        assert record['instance'] == row
        registration().require(record['instance'], 'train')
        record['pair_seed'] = row['seed']
        if human or success:
            store_payload(payload, (human, success))
            record.update(data=payload.name, samples_sha256=digest_file(payload))
        write(pending, record)
    assert record['instance_id'] == ident(row)
    assert (record['human_samples'], record['success_samples']) == (len(human), len(success))
    assert record['effective_update'] == bool(human) and record['called'] == (record['first_alarm'] is not None)
    return record, human, success


def save_weights(model, method, folder, k):
    import torch
    from guard_adapt.v3.baselines.online import store_payload

    if not k:
        return
    path = folder / (f'head-{k}.pkl' if method == FLOW else f'adapter-{k}.pkl')
    if path.exists():
        return
    if method == FLOW:
        state = model.export_head()
        tensors = list(state.values())
    else:
        state = model.export_adapters()
        tensors = [t for pair in state['layers'].values() for t in pair]
    assert tensors and all(t.device.type == 'cpu' and t.dtype == torch.bfloat16 for t in tensors)
    store_payload(path, state)


def holdout(model, folder, target, k, ledger, method, variant, arm, base, bridge, p, tau):
    import torch
    from guard_adapt.v3.phase3 import evaluate as legacy_eval
    from guard_adapt.v3.phase3.statistics import monitoring, paired, sr

    dest = folder / f'k{target}/cell.json'
    status = 'PASS' if k == target else 'STREAM_EXHAUSTED'
    if dest.is_file():
        previous = read(dest)
        assert (previous['actual_k'], previous['status'], previous['n_stream']) == (k, status, len(ledger))
        return
    assessed = folder / f'actual-{k}'
    fold = p['folds'][variant]
    context = dict(method=method, variant=variant, target_k=target, actual_k=k)
    active = 'active_bridge' if method == TIMELY else 'elapsed' if method == ELAPSED else 'dd'
    save_weights(model, method, folder, k)
    progress('holdout', **context)
    torch.cuda.reset_peak_memory_stats()
    cohorts = {}
    for side, rows in (('main', fold['main']), ('clean', p['clean'])):
        for row in rows:
            registration().require(row, 'evaluate')
        ref = [base[key(row)] for row in rows]
        rr = ref
        if k:
            def commit(path, rec):
                write(path, rec)
                progress('holdout_episode', **context, cohort=side, episode=path.stem)

            with patch.object(legacy_eval, 'OUT', OUT), patch.object(legacy_eval, 'write', commit):
                rr = legacy_eval.evaluate(model, assessed / side, rows, bridge)
        for rec, row in zip(rr, rows, strict=True):
            assert rec['instance'] == row and rec['pair_seed'] == row['seed']
        markers = [dict(r, gate_tau=tau) for r in rr] if method == TIMELY else rr
        metrics = monitoring(markers, p, (active, 'dd') if active != 'dd' else ('dd',))
        cohorts[side] = dict(sr=sr(rr), vs_base=paired(rr, ref), monitors=metrics,
                             evidence=str((assessed / side).relative_to(OUT)) if k else 'frozen',
                             episodes=[{name:r[name] for name in ('instance_id', 'pair_seed', 'success')} for r in rr])
    updates = [r['update'] for r in ledger if r['effective_update']]
    assert len(updates) == k
    steps = sum(r['human_steps'] for r in ledger)
    pair = cohorts['main']['vs_base']
    cell = dict(method=method, variant_id=variant, kind=fold['kind'], stream_seed=0,
                target_k=target, actual_k=k, status=status, assessed_model=arm if k else 'Base',
                n_stream=len(ledger), human_steps=steps, calls=sum(r['called'] for r in ledger),
                update_seconds=sum(r['seconds'] for r in updates),
                peak_training_GiB=max((r['peak_bytes'] for r in updates), default=0)/2**30,
                peak_evaluation_GiB=torch.cuda.max_memory_allocated()/2**30, gate_threshold=tau,
                rohe=(pair['gained']-pair['lost'])/steps if steps else None, **cohorts)
    write(dest, cell)


def stream(model, p, base, bridge, method, variant, locks):
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3 import paired_v3
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v3.phase3 import streams
    from guard_adapt.v3.train_v3 import train_update
    from .flowdagger_fair import FairFlowPolicy

    fold = p['folds'][variant]
    targets = p['targets']
    folder = OUT / 'main' / method / variant.split('/')[1] / 'seed-0'
    committed = folder / 'stream.json'
    if committed.is_file():
        prior = read(committed)
        assert (prior['method'], prior['variant_id'], prior['stream_seed'], prior['targets']) == (method, variant, 0, targets)
        remove_samples(folder)
        return
    arm = 'Flow' if method == FLOW else 'D' if method == 'Arm D' else 'C'
    model.set_arm('Base')
    model.__class__ = FairFlowPolicy if method == FLOW else MergedPolicy
    model.set_arm(arm, seed('diag-init', 'C' if method == FLOW else arm, variant))
    anchors, clean = [], []
    if method == FLOW:
        model.locked = locks[FLOW]
    else:
        assert model.monitor_stride == 5 and model.bypass == (arm == 'C')
        if arm == 'C':
            assert all(layer.merge_enabled for layer in model.adapters.values())
        with patch.object(streams, 'OUT', OUT):
            anchors, clean = streams.clean_pools(model, method == REPLAY)
    threshold_key = {TIMELY:'bridge_threshold', ELAPSED:'elapsed_threshold'}.get(method, 'dd_threshold')
    tau = p['monitor_locks'][threshold_key]
    k = 0
    ledger, human, successes = [], [], []
    for idx, row in enumerate(fold['stream']):
        progress('deployment', method=method, variant=variant, episode=idx+1, actual_k=k)
        final = folder / f'stream-{idx:03d}.json'
        prior = read(final) if final.is_file() else None
        rec, new_human, new_success = deployment(folder, idx, row, model, method, bridge, tau, locks)
        human.extend(new_human)
        successes.extend(new_success)
        if method == TIMELY:
            assert rec['threshold_before'] == tau
            tau = rec['threshold_after']
        if prior is not None:
            assert {name:value for name,value in prior.items() if name != 'update'} == rec
        rec['update'] = None
        if rec['effective_update']:
            k += 1
            if method == FLOW:
                update = model.fit(human, successes, seed('diag-update', variant, arm, k))
                digest = model.digest()
            else:
                update = train_update(model, human, successes, anchors, clean, arm=arm, group=variant, k=k,
                                      recipe=1, method=REPLAY if method == REPLAY else 'VelAnc',
                                      replay_micro=prior['update']['student_forward_batch'] if prior else None)
                digest = paired_v3._weights_digest(model)
            rec['update'] = dict(update, weights_sha256=digest)
            if prior:
                assert prior['update']['weights_sha256'] == digest, 'Resumed update differs from committed weights'
        if prior is None:
            write(final, rec)
        ledger.append(prior or rec)
        progress('deployment_committed', method=method, variant=variant, episode=idx+1, actual_k=k)
        if rec['effective_update'] and k in targets:
            holdout(model, folder, k, k, ledger, method, variant, arm, base, bridge, p, tau)
        if k == max(targets):
            break
    for target in targets:
        if target > k:
            holdout(model, folder, target, k, ledger, method, variant, arm, base, bridge, p, tau)
    cells = [read(folder / f'k{target}/cell.json') for target in targets]
    write(committed, dict(method=method, variant_id=variant, stream_seed=0, targets=targets, actual_k=k,
                          n_stream=len(ledger), calls=sum(r['called'] for r in ledger), cells=cells))
    remove_samples(folder)
    model.set_arm('Base')
    model.__class__ = MergedPolicy
    progress('stream_committed', method=method, variant=variant, seed=0, actual_k=k)


def run():
    # An explicit acceptance receipt distinguishes a completed Stage 0 from an interrupted manifest write.
    assert (OUT / 'stage0_acceptance.json').is_file() and __debug__
    flow_path = DEV / 'flowdagger_fair_lock.json'
    timely_path = DEV / 'timelydagger_fair_lock.json'
    assert flow_path.is_file() and timely_path.is_file(), 'Stage 1 dev locks required'
    occupied = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
                                       text=True).strip()
    if occupied:
        raise RuntimeError(f'GPU occupied by compute PID(s) {occupied}')
    isolate_runtime()
    from .flowdagger_fair import load_lock as load_flow
    from .timelydagger_fair import load_lock as load_timely

    locks = {FLOW:load_flow(flow_path), TIMELY:load_timely(timely_path)}
    verify_manifest()
    from .simulator_fair import configure
    from guard_adapt.v3.baselines import online
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v3.seal_v3 import SealV3

    configure()
    gate = registration()
    p = read(ARCHIVE / 'phase3_protocol.json')
    assert p['targets'] == [5, 10] and p['baseline_seed'] == 0 and p['monitor_locks']['elapsed_threshold'] == 337.0
    rows = [read(file) for file in sorted((ARCHIVE / 'frozen').glob('episode-*.json'))]
    base = {key(r['instance']):r for r in rows}
    assert len(base) == len(rows) == 505
    for row, rec in zip(p['original'] + p['extra'], rows, strict=True):
        gate.require(row, 'evaluate')
        assert rec['instance'] == row and rec['pair_seed'] == row['seed']
    assert p['monitor_locks']['bridge_threshold'] == locks[TIMELY]['tau_0'] == 80.47368459932825
    receipt = dict(methods=list(METHODS), targets=p['targets'], stream_seed=0,
                   protocol_sha256=digest_file(ARCHIVE / 'phase3_protocol.json'),
                   archive_manifest_sha256=digest_file(OUT / 'archived_guardadapt_manifest.json'),
                   flow_dev_lock_sha256=digest_file(flow_path), timely_dev_lock_sha256=digest_file(timely_path),
                   implementation_sha256={f:digest_file(Path(__file__).with_name(f)) for f in
                       ('driver_fair.py', 'simulator_fair.py', 'flowdagger_fair.py', 'timelydagger_fair.py')})
    write(OUT / 'continuation_receipt.json', receipt, once=True)
    assert SealV3.from_disk().sealed_hits == 0
    online.OUT = OUT
    bridge = Bridge.load()
    assert len(bridge.basis) == 226
    progress('stage2_start')
    model = MergedPolicy()
    variants = [v for v,fold in p['folds'].items() if fold['kind'] in ('camera', 'noise')]
    assert len(variants) == 10
    for method in METHODS:
        for variant in variants:
            stream(model, p, base, bridge, method, variant, locks)
        gc.collect()
        progress('method_finished', method=method)
    assert SealV3.from_disk().sealed_hits == 0
    assert len(list((OUT / 'main').glob('*/*/seed-0/stream.json'))) == 50
    assert len(list((OUT / 'main').glob('*/*/seed-0/k*/cell.json'))) == 100
    assert not list((OUT / 'main').rglob('samples-*.pkl.gz'))
    progress('stage2_complete')


def main():
    guard_writes()
    assert shutil.disk_usage(OUT).free > 150e9
    with (OUT / 'driver.lock').open('a+') as lock, (DEV / 'gpu.lock').open('rb') as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except BaseException:
            error = traceback.format_exc()
            write(OUT / f'failure-{time.time_ns()}.json', dict(traceback=error, epoch=time.time()))
            progress('interrupted', exception=error.splitlines()[-1])
            raise


if __name__ == '__main__':
    main()
