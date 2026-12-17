"""Include the RAM amendment in the original hardware audit's atomic publication."""
from unittest.mock import patch

from ..hw_replay import audit as hardware_audit
from ..hw_replay.amendment import AMENDMENT as HARDWARE_AMENDMENT
from ..runtime import OUT, digest
from .amendment import AMENDMENT, DEV_CHECK, validate


def final_audit():
    validate()
    original_write = hardware_audit.write

    def publish(path, result, **kwargs):
        if path == OUT / "sealed_v2_ledger_audit.json":
            result.update(ram_guard_amendment_sha256=digest(AMENDMENT),
                          hardware_amendment_sha256=digest(HARDWARE_AMENDMENT),
                          dev_fast_eval_check_sha256=digest(DEV_CHECK))
        return original_write(path, result, **kwargs)

    with patch.object(hardware_audit, "write", publish):
        return hardware_audit.final_audit()
