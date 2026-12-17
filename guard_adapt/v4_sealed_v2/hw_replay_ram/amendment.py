"""Seal the RAM admission revision against the hardware and Dev validation receipts."""
from pathlib import Path

from .. import runtime
from ..hw_replay import amendment as hardware
from ..hw_replay.runtime_patch import apply
from ..registration import LOCK, PROTOCOL, RECEIPT
from ..runtime import CODE, DEV, OUT, digest, read, write

AMENDMENT = OUT / 's2_hw_ram_guard_amendment.json'
DEV_CHECK = DEV / 'fast_eval_check.json'
GIB = 2 ** 30


def verified_dev_modes():
    dev = read(DEV_CHECK)
    lock = read(LOCK)
    assert digest(DEV_CHECK) == lock['evidence_sha256'][DEV_CHECK.name]
    assert digest(CODE / 'frozen/fast_eval.py') == dev['source_sha256'] == lock['sources']['guard_adapt/v4/fast_eval.py']
    assert dev['validation_source_sha256'] == lock['sources']['guard_adapt/v4/fast_eval_check.py']
    assert dev['status'] == 'PASS' and dev['selected_mode'] == 'P' and dev['sealed_hits'] == 0
    assert len(dev['action_cases']) == 8 and len(dev['cases']) == 20
    legacy = dev['legacy']
    assert len(legacy['success']) == len(legacy['steps']) == 20
    modes = {}
    for name, width in [('P', 8), ('C', 4)]:
        mode = dev['modes'][name]
        assert mode['pass'] is True and mode['width'] == width and mode['micro'] == 4 and mode['monitor'] is False
        assert mode['action_errors'] == [0.0] * 8 and mode['action_max_abs'] == 0.0
        assert mode['success_matches_20'] == 20 and mode['steps_match_20'] is True
        assert mode['success'] == legacy['success'] and mode['steps'] == legacy['steps']
        modes[name] = {key: mode[key] for key in ('width', 'micro', 'monitor', 'action_max_abs',
                                                  'success_matches_20', 'steps_match_20', 'pass')}
    return modes


def document():
    # This verifies the frozen Dev lock, original registration, both archives, all
    # hardware package hashes, GPU identity, and the prior state/RGB validation.
    hardware.validate()
    modes = verified_dev_modes()
    from . import evaluator
    assert evaluator.RAM_RESERVE_BYTES == 8*GIB and evaluator.OPEN_MARGIN_BYTES == 2*GIB
    assert evaluator.ALLOWED_WIDTHS == (8, 4)
    package = Path(__file__).resolve().parent
    assert package == CODE / 'hw_replay_ram'
    return dict(status='PASS', purpose='Resume incomplete sealed-v2 work under the amended host-memory policy.',
                hardware_amendment_sha256=hardware.readonly(hardware.AMENDMENT),
                hardware_check_sha256=hardware.readonly(hardware.CHECK),
                registered_protocol_sha256=hardware.readonly(PROTOCOL), unseal_sha256=hardware.readonly(RECEIPT),
                dev_lock_sha256=digest(LOCK), dev_fast_eval_check_sha256=digest(DEV_CHECK),
                frozen_fast_eval_sha256=digest(CODE / 'frozen/fast_eval.py'), dev_observed_modes=modes,
                dev_action_cases=8, dev_paired_episodes=20,
                implementation={str(p.relative_to(CODE)): digest(p) for p in sorted(package.glob('*.py'))},
                hardware_runtime_patch_sha256=digest(CODE / 'hw_replay/runtime_patch.py'),
                free_disk_floor_bytes=runtime.FLOOR, evaluation_footprint_limit_bytes=runtime.LIMIT,
                ram_policy=dict(host_memavailable_reserve_bytes=8*GIB, renderer_start_buffer_bytes=2*GIB,
                                renderer_start_minimum_bytes=10*GIB, modes=['P','C'], widths=[8,4],
                                micro=4, monitor=False, recover=True, minimum_width=4,
                                installed_after_original_engine_initialize=True,
                                fallback='Resume missing episodes at width 4 following an eligible width-8 memory failure. A continuing failure at width 4 propagates.'),
                numerical_scope='Host RAM threshold and validated concurrency only. Frozen simulation, inference microbatch, actions, seeds, adaptive updates and scoring are inherited unchanged.',
                outer_recovery=dict(max_host_ram_restarts=50, wait_for_memavailable_bytes=30*GIB,
                                    trigger='Host RAM reserve failure', log='hw_supervise.log'),
                checkpoint_policy='Reuse and validate committed episode records. Existing deployment bills, rosters, method parameters, seeds and checkpoints remain bound by the hardware amendment.')


def validate():
    apply()
    runtime.isolate()
    hardware.readonly(AMENDMENT)
    expected = document()
    assert read(AMENDMENT) == expected, 'RAM guard amendment does not match the registered code or evidence'


def main():
    apply()
    runtime.isolate()
    if AMENDMENT.exists():
        validate()
    else:
        write(AMENDMENT, document(), once=True, readonly=True)
    print('RAM guard amendment verified', hardware.readonly(AMENDMENT), flush=True)


if __name__ == '__main__':
    main()
