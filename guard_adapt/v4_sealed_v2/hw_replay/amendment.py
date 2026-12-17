"""Verify the original chain and bind the NVIDIA repeat to the archived attempts."""
import math
import re
from itertools import combinations
from pathlib import Path

from .. import runtime
from ..registration import PROTOCOL, RECEIPT, verify_lock
from ..replay import amendment as prior
from ..runtime import CODE, OUT, digest, read, write
from ..seal import registered
from .runtime_patch import MIN_FREE_MIB, apply

CHECK = OUT / 's2_hw_reset_determinism_check.json'
AMENDMENT = OUT / 's2_hw_egl_amendment.json'
ARCHIVE = OUT / 'attempt2_llvmpipe_archive'
ARCHIVE_RECEIPT = OUT / 's2_attempt2_llvmpipe_archive.json'
VENDOR = Path('/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
FIELDS = {'observation/image', 'observation/wrist_image', 'observation/state'}


def readonly(path):
    assert path.is_file() and not path.is_symlink() and path.stat().st_mode & 0o777 == 0o444, path
    return digest(path)


def original_chain():
    # The old amendment rebuilds both compatibility receipts and its software-renderer
    # evidence without configuring that renderer or starting a simulator.
    prior.validate()
    protocol = read(PROTOCOL)
    receipt = read(RECEIPT)
    assert receipt['protocol_sha256'] == readonly(PROTOCOL)
    assert verify_lock() == protocol['hashes'] == receipt['metadata_hashes']
    assert registered().sealed_hits == 0
    for name, expected in protocol['implementation'].items():
        assert digest(CODE / name) == expected, name
    assert runtime.old_trees() == protocol['prior_sealed_tree_digests']
    hashes = {path.name: readonly(path) for path in (
        PROTOCOL, RECEIPT, OUT / 'runtime_bindings_receipt.json', OUT / 'wire_compatibility_receipt.json',
        prior.CHECK, prior.AMENDMENT, prior.MANIFEST,
        OUT / 's2_shadow_pairing_incident.json', OUT / 's2_interrupted_row_reset_digest.json',
    )}
    for name, key in [('static_audit', 'static_audit_sha256'), ('leakage_tests', 'leakage_sha256'),
                      ('transport_tests', 'transport_tests_sha256')]:
        path = OUT / f's2_0_{name}.json'
        assert digest(path) == receipt[key], name
        hashes[path.name] = receipt[key]
    for path in (OUT / 'reset_validation_attempts').glob('*.json'):
        assert readonly(path) == read(prior.AMENDMENT)['failed_validation_sha256'][path.name]
    for name, expected in read(prior.MANIFEST)['incident_files'].items():
        if name.startswith('s2_'):
            assert digest(OUT / name) == expected
    return hashes


STRICT_ARCHIVE = OUT / 's2_hw_strict_archive'
STRICT_BLOCK_SHA = '7170f7edeadff3c44a44ca561addffc353ac9d55cf3006abb8045fd93f98e51b'
STRICT_CHECK_SHA = '088c1e6fc6b5702599306434a3ac9388b761a106523273890a5e7e620992aedd'
STATE = 'observation/state'
RGB = ('observation/image', 'observation/wrist_image')
THRESHOLDS = dict(state_reset_and_steps_bitwise_equal=True, state_max_abs=0.0, rgb_max_abs=2)


def strict_archive():
    blocked_path = STRICT_ARCHIVE / AMENDMENT.name
    assert readonly(blocked_path) == STRICT_BLOCK_SHA
    blocked = read(blocked_path)
    assert blocked['status'] == 'BLOCKED' and blocked['production_authorized'] is False
    hashes = {AMENDMENT.name: STRICT_BLOCK_SHA, CHECK.name: readonly(STRICT_ARCHIVE / CHECK.name)}
    assert hashes[CHECK.name] == STRICT_CHECK_SHA == blocked['hardware_check_sha256']
    original = blocked['original_failed_attempt']
    assert readonly(STRICT_ARCHIVE / original) == readonly(OUT / original) == blocked['original_failed_attempt_sha256'] == STRICT_CHECK_SHA
    hashes[original] = STRICT_CHECK_SHA
    for name, expected in blocked['implementation'].items():
        assert digest(STRICT_ARCHIVE / name) == expected, name
        hashes[name] = expected
    xml = 's2_hw_preflight_tests.xml'
    assert digest(STRICT_ARCHIVE / xml) == blocked['preflight_tests_sha256']
    hashes[xml] = blocked['preflight_tests_sha256']
    return hashes


def check_case(case):
    trials = case['trials']
    assert [t['temperature'] for t in trials] == ['fresh', 'warm', 'fresh', 'warm']
    for trial in trials:
        assert len(trial['hashes']) == 11
        for frame in trial['hashes']:
            assert set(frame) == FIELDS and all(re.fullmatch(r'[0-9a-f]{64}', h) for h in frame.values())
    observed = {k: len({t['hashes'][0][k] for t in trials}) for k in FIELDS}
    assert case['unique_reset_hashes'] == observed and observed[STATE] == 1
    assert all(len({t['hashes'][step][STATE] for t in trials}) == 1 for step in range(1, 11))
    assert case['state_reset_bitwise_equal'] and case['state_steps_bitwise_equal']
    reset = case['reset_max_abs']
    assert set(reset) == FIELDS and reset[STATE] == case['state_steps_max_abs'] == 0
    pairs = case['paired_errors']
    assert [p['trial_indices'] for p in pairs] == [list(pair) for pair in combinations(range(4), 2)]
    for pair in pairs:
        a, b = pair['trial_indices']
        assert len(pair['frames']) == 11
        for pos, frame in enumerate(pair['frames']):
            assert frame[STATE]['bitwise_equal'] and frame[STATE]['max_abs'] == 0
            for key in RGB:
                detail = frame[key]
                assert 0 <= detail['max_abs'] <= 2
                assert (trials[a]['hashes'][pos][key] == trials[b]['hashes'][pos][key]) == (detail['max_abs'] == 0)
    for phase in ('rgb_reset', 'rgb_steps'):
        frames = [f for p in pairs for f in (p['frames'][:1] if phase == 'rgb_reset' else p['frames'][1:])]
        metrics = case[phase]
        assert set(metrics) == set(RGB)
        for key, stats in metrics.items():
            assert 0 <= stats['mean_abs'] <= stats['max_abs'] <= THRESHOLDS['rgb_max_abs']
            assert stats['max_abs'] == max(f[key]['max_abs'] for f in frames)
            for metric in ('sum_abs', 'values_compared', 'changed_values'):
                assert stats[metric] == sum(f[key][metric] for f in frames)
            assert stats['values_compared'] > 0 and math.isclose(stats['mean_abs'], stats['sum_abs'] / stats['values_compared'])
            if phase == 'rgb_reset':
                assert stats['max_abs'] == reset[key] and (observed[key] == 1) == (reset[key] == 0)
    assert case['passed'] is True


def check_hardware(protocol):
    from ..replay.check import cases
    check = read(CHECK)
    assert check['status'] == 'PASS' and check['order'] == ['fresh', 'warm', 'fresh', 'warm']
    assert check['protocol_sha256'] == digest(PROTOCOL) and check['unseal_sha256'] == digest(RECEIPT)
    assert check['thresholds'] == THRESHOLDS
    assert check['fixed_action_steps'] == 10 and set(check['cases']) == {*protocol['fold_order'], 'clean'}
    assert len(check['cases']) == 11
    gpu = check['gpu_admission']
    assert gpu['ready'] is True and gpu['own_other_pids'] == [] and gpu['gpu_index'] == 0
    assert MIN_FREE_MIB == gpu['min_free_mib'] == 45_000 and gpu['free_mib'] >= MIN_FREE_MIB
    original = read(STRICT_ARCHIVE / AMENDMENT.name)['original_failed_attempt']
    assert check['prior_strict_failures'][Path(original).name] == STRICT_CHECK_SHA
    for name, expected in check['prior_strict_failures'].items():
        assert name == Path(name).name
        assert readonly(OUT / 'hw_reset_validation_attempts' / name) == expected
    for name, expected in check['implementation'].items():
        path = (CODE / name).resolve()
        assert path.is_relative_to(CODE) and digest(path) == expected, name
    for name, role, row in cases(protocol):
        case = check['cases'][name]
        assert case['row'] == row and case['role'] == role
        check_case(case)
    paths = {VENDOR.resolve()}
    assert check['hardware']
    for hw in check['hardware']:
        for field in ('gl_vendor', 'gl_renderer'):
            value = hw[field].casefold()
            assert 'nvidia' in value and 'mesa' not in value and 'llvmpipe' not in value, hw
        assert hw['llvmpipe_threads'] == [] and hw['egl_vendor_library'] == str(VENDOR), hw
        libs = [Path(p) for p in hw['libraries']]
        assert all(p.is_absolute() and p.is_file() for p in libs), libs
        assert any(p.name.startswith('libEGL_nvidia.so') for p in libs), libs
        paths.update(p.resolve() for p in libs)
    return {str(path): digest(path) for path in sorted(paths)}


def measured_determinism(path):
    cases = read(path)['cases']
    nonzero = {}
    for name, case in cases.items():
        reset = {k: case['reset_max_abs'][k] for k in RGB}
        steps = {k: case['rgb_steps'][k]['max_abs'] for k in RGB}
        if any(reset.values()) or any(steps.values()):
            nonzero[name] = dict(shift_id=case['row']['shift_id'], reset_max_abs=reset, ten_step_max_abs=steps)
    return dict(cases=len(cases), rgb_zero_error_cases=len(cases)-len(nonzero), rgb_nonzero=nonzero,
                state_exact_cases=sum(c['unique_reset_hashes'][STATE] == 1 and c['reset_max_abs'][STATE] == 0
                                      and c['state_steps_bitwise_equal'] and c['state_steps_max_abs'] == 0
                                      for c in cases.values()))


def document():
    assert runtime.FLOOR == 2_000_000_000 and runtime.LIMIT == 1_500_000_000
    original = original_chain()
    archive = read(ARCHIVE_RECEIPT)
    assert readonly(ARCHIVE / 'attempt2.tar.gz') == archive['tar_sha256']
    assert readonly(ARCHIVE / 'files.json') == archive['index_sha256']
    strict = strict_archive()
    graphics_binaries = check_hardware(read(PROTOCOL))
    return dict(
        status='PASS', production_authorized=True, renderer='NVIDIA hardware EGL', graphics_binaries=graphics_binaries,
        verified_receipts=original, original_protocol_sha256=original[PROTOCOL.name],
        preflight_tests_sha256=digest(OUT / 's2_hw_preflight_tests.xml'),
        strict_preflight_archive=STRICT_ARCHIVE.name, strict_preflight_archive_sha256=strict,
        preflight_thresholds=THRESHOLDS, preflight_gpu_admission=read(CHECK)['gpu_admission'],
        reason='Authorized NVIDIA EGL hardware replay with identical physics and up to two RGB levels of rasterization variation on reset and fixed actions.',
        earlier_strict_measurements=measured_determinism(STRICT_ARCHIVE / CHECK.name),
        repeated_measurements=measured_determinism(CHECK),
        gpu_policy=dict(gpu_index=0, minimum_free_mib=MIN_FREE_MIB, forbid_other_compute_pids_of_same_uid=True,
                        other_users_allowed=True, sealed_gpu_lease=True),
        hardware_check_sha256=readonly(CHECK), attempt2_archive_receipt_sha256=readonly(ARCHIVE_RECEIPT),
        attempt2_archive_sha256=archive['tar_sha256'], attempt2_index_sha256=archive['index_sha256'],
        implementation={str(p.relative_to(CODE)): digest(p) for p in sorted((CODE / 'hw_replay').glob('*.py'))},
        free_disk_floor_bytes=runtime.FLOOR, prior_free_disk_floor_bytes=150_000_000_000,
        evaluation_footprint_limit_bytes=runtime.LIMIT,
        rng_sha256=digest(CODE / 'replay/rng.py'),
        frozen_kernel_sha256={name: digest(CODE / 'frozen' / name) for name in ('fast_eval.py', 'deployment.py')},
        scope='Repeat the registered 270 Base rows and all 88 streams. Exclude both archived attempts from primary outcomes and costs.',
        attempt1='Unseeded constructor and reset. Preserve committed costs and disclose missing costs from interrupted calls.',
        attempt2='Software llvmpipe rasterization and a shared-filesystem 150 GB floor. Preserve as an excluded engineering attempt.',
        rng='Seed Python, NumPy and environment using the registered constructor identity and row reset seed.',
        numerical_protocol='Frozen mode P, width 8, microbatch 4, monitor disabled in held-out evaluation.',
        production_reset='Require exact state hashes. Record RGB fingerprints and bounded pixel drift. Stop on state mismatch or max RGB absolute error above 5.',
        counterfactual='Commit the initial call, bill and raw samples before running the frozen pre-update shadow. Record both first alarms, their signed difference when defined, and shadow success.',
    )


def validate():
    apply()
    runtime.isolate()
    readonly(AMENDMENT)
    assert read(AMENDMENT) == document()
    assert not (OUT / 's2_replay_integrity_stop.json').exists()


def main():
    apply()
    runtime.isolate()
    if AMENDMENT.is_file():
        validate()
        return
    assert not any((OUT / name).exists() for name in ('base', 'streams', 'reset_fingerprints'))
    assert not (OUT / 's2_replay_integrity_stop.json').exists()
    write(AMENDMENT, document(), once=True, readonly=True)
    print('Hardware EGL amendment sealed', digest(AMENDMENT), flush=True)


if __name__ == '__main__':
    main()
