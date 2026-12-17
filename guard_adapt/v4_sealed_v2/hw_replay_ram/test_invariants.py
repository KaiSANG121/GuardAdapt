"""The original hardware suite also runs in the final worker; verify the RAM supplement."""
from .. import runtime
from ..hw_replay import amendment as hardware
from ..hw_replay.runtime_patch import apply
from ..runtime import OUT, digest, read
from .amendment import AMENDMENT, DEV_CHECK, GIB, validate, verified_dev_modes


def test_ram_guard_preregistration_and_dev_validation():
    apply()
    runtime.isolate()
    validate()
    receipt = read(AMENDMENT)
    assert receipt['hardware_amendment_sha256'] == hardware.readonly(hardware.AMENDMENT)
    assert receipt['dev_observed_modes'] == verified_dev_modes()
    assert receipt['ram_policy']['widths'] == [8, 4] and receipt['ram_policy']['micro'] == 4
    assert receipt['ram_policy']['renderer_start_minimum_bytes'] == 10 * GIB
    assert receipt['outer_recovery']['wait_for_memavailable_bytes'] == 30 * GIB
    assert receipt['outer_recovery']['max_host_ram_restarts'] == 50


def test_completed_ram_guard_ledger_evidence():
    apply()
    runtime.isolate()
    ledger = read(OUT / 'sealed_v2_ledger_audit.json')
    assert ledger['status'] == 'PASS' and ledger['production_denials'] == 0
    assert ledger['ram_guard_amendment_sha256'] == hardware.readonly(AMENDMENT)
    assert ledger['hardware_amendment_sha256'] == hardware.readonly(hardware.AMENDMENT)
    assert ledger['dev_fast_eval_check_sha256'] == digest(DEV_CHECK)
