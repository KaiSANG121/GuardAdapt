from ..runtime import DEV,ROOT,OUT,read,digest,isolate
from ..registration import PROTOCOL,RECEIPT,verify_lock
from ..seal import registered
from ..preregister import leakage


def test_lock_and_role_matrix():
    isolate()
    p=read(PROTOCOL)
    assert verify_lock()==p["hashes"]
    assert leakage(p)==read(OUT/"s2_0_leakage_tests.json")
    assert registered().sealed_hits==0
    assert read(RECEIPT)["protocol_sha256"]==digest(PROTOCOL)
    assert all(q.stat().st_mode&0o777==0o444 for q in (PROTOCOL,RECEIPT))


def test_fail_closed_write_paths():
    import pytest
    for path in (DEV/"forbidden-b2-test",ROOT/"guard_adapt/v4/forbidden-b2-test",ROOT/"outputs/guard_adapt_v3/forbidden-b2-test"):
        with pytest.raises(PermissionError):
            with path.open("xb"):pass


def test_completed_ledger_and_resources():
    from .audit import no_residue
    a=read(OUT/"sealed_v2_ledger_audit.json")
    assert (a["main_streams"],a["safety_streams"],a["checkpoints"])==(72,16,160)
    assert no_residue() and a["production_denials"]==0 and a["minimum_free_bytes"]>150_000_000_000
    assert a["peak_bytes"]<1_500_000_000
