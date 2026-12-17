"""Bind the authorized repeat to the original queues and byte-verified first attempt."""
from pathlib import Path

from ..registration import PROTOCOL, RECEIPT, verify_lock
from ..runtime import CODE, OUT, digest, isolate, read, write
from ..wire.compat import validate as validate_original
from .archive import ARCHIVE, MANIFEST
from .raster import SETTINGS

AMENDMENT=OUT/"s2_determinism_amendment.json"
CHECK=OUT/"s2_reset_determinism_check.json"


def document():
    archive=read(MANIFEST)
    assert digest(ARCHIVE/"base_and_streams.tar")==archive["tar_sha256"]
    assert digest(ARCHIVE/"files.json")==archive["index_sha256"]
    for n,h in archive["incident_files"].items():
        assert digest(ARCHIVE/n)==h
    check=read(CHECK)
    p=read(PROTOCOL)
    assert check["status"]=="PASS" and set(check["cases"])=={*p["fold_order"],"clean"}
    for case in check["cases"].values():
        assert case["all_steps_equal"] and set(case["unique_reset_hashes"].values())=={1}
    for name,h in check["implementation"].items():
        assert digest(CODE/"replay"/name)==h
    validate_original()
    assert verify_lock()==p["hashes"]
    return dict(reason="Light D5 reset and shadow non-reproducibility in the original attempt",
        consent="User authorized retention of the entire first attempt and symmetric deterministic reevaluation on the same registered instances.",
        scope="Repeat all 270 Base and all 88 adaptive streams from their registered initial models. Attempt 1 is excluded from the analysis and billed descriptively only where recoverable.",
        rng="SHA-256 of [suite,name] before construction; registered integer seed before reset for Python, NumPy and env.seed. Renderer PYTHONHASHSEED=0.",
        raster=SETTINGS, graphics_binaries={str(p.resolve()):digest(p) for p in map(Path,(
            "/lib/x86_64-linux-gnu/libEGL_mesa.so.0","/usr/lib/x86_64-linux-gnu/dri/swrast_dri.so",
            SETTINGS["__EGL_VENDOR_LIBRARY_FILENAMES"]))},
        production_checks="Cross-method reset hashes, pre-shadow evidence and exact observation/action prefixes. Stop on mismatch.",
        original_protocol_sha256=digest(PROTOCOL),original_unseal_sha256=digest(RECEIPT),
        reset_check_sha256=digest(CHECK),archive_receipt_sha256=digest(MANIFEST),
        original_incident_sha256=digest(OUT/"s2_shadow_pairing_incident.json"),
        failed_validation_sha256={q.name:digest(q) for q in sorted((OUT/"reset_validation_attempts").glob("*.json"))},
        implementation={f.name:digest(f) for f in sorted((CODE/"replay").glob("*.py"))})


def validate():
    assert AMENDMENT.stat().st_mode&0o777==0o444
    assert read(AMENDMENT)==document()
    assert not (OUT/"s2_replay_integrity_stop.json").exists()


if __name__=="__main__":
    isolate()
    assert not any((OUT/d).exists() for d in ("base","streams","reset_fingerprints"))
    write(AMENDMENT,document(),once=True,readonly=True)
    print("Determinism amendment verified and sealed",flush=True)
