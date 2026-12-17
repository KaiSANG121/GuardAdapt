"""Phase 2B provenance, isolation and atomic experiment receipts."""
from pathlib import Path
import gzip
import hashlib
from importlib import metadata
import json
import os
import shutil
import time

from guard_adapt.v3.inventory_v3 import ROOT, V3, atomic, write

OUT = V3 / "phase2b_baselines"
HISTORY = V3 / "overnight_p1_p2a"
VENV = Path("/home/dky/vla-failure-recovery/.venvs/openpi")
SCOPE = [ROOT/"libero_probe", *(ROOT/"outputs"/s for s in ("guard_adapt_gate0","guard_adapt_diag","guard_adapt_diag_e")),
         HISTORY, V3/"sealed_manifests"]
NEW = [OUT, V3/"hf_cache", V3/"robometer_venv", ROOT/"guard_adapt/v3/baselines", ROOT/"guard_adapt/v3/merged_lora.py"]


def entries(paths):
    for path in paths:
        if not (path.exists() or path.is_symlink()):
            continue
        yield path
        if path.is_dir() and not path.is_symlink():
            for base, dirs, files in os.walk(path, onerror=lambda e: (_ for _ in ()).throw(e)):
                yield from (Path(base)/name for name in dirs + files)


def allocated():
    return sum(p.lstat().st_blocks*512 for p in entries(NEW))


def audit_other_outputs(start=False):
    # These pre-existing, non-GuardAdapt outputs were outside the original B0 manifest.
    dest=OUT/"historical_outputs_before.json.gz"
    if dest.exists():
        with gzip.open(dest,"rt") as f:
            prior=json.load(f)
        roots=list(map(Path,prior["roots"]))
    else:
        assert start
        roots=sorted(p for p in (ROOT/"outputs").iterdir() if p!=V3 and p not in SCOPE)
    tree={}
    for p in entries(roots):
        st=p.lstat()
        tree[str(p)]=[st.st_size,st.st_mtime_ns]
    if not dest.exists():
        prior=dict(epoch=time.time(),roots=list(map(str,roots)),entries=tree)
        atomic(dest,gzip.compress(json.dumps(prior,separators=(",",":")).encode(),compresslevel=2))
    diff=sorted(p for p in prior["entries"].keys()|tree.keys() if prior["entries"].get(p)!=tree.get(p))
    return dict(epoch=prior["epoch"],paths=len(tree),roots=prior["roots"],changed=diff)


def audit(start=False):
    assert all(p.is_dir() for p in SCOPE)
    tree = {}
    for p in entries([*SCOPE, *sorted((ROOT/"guard_adapt").glob("*.py"))]):
        st = p.lstat()
        tree[str(p)] = (st.st_mode, st.st_size, st.st_mtime_ns)
    site = VENV/"lib/python3.11/site-packages"
    stub = site/"numpydantic/ndarray.pyi"
    packages = sorted((d.metadata["Name"], d.version, hashlib.sha256(
        (d.read_text("METADATA") or d.read_text("PKG-INFO") or "").encode()).hexdigest())
        for d in metadata.distributions(path=[str(site)]))
    assert any(n.lower()=="transformers" and v=="4.53.2" for n,v,_ in packages)
    package_snapshot = {"packages": [list(p) for p in packages], "stub_bytes": stub.stat().st_size,
                        "stub_sha256": hashlib.sha256(stub.read_bytes()).hexdigest()}
    archive = OUT/"protected_before.json.gz"
    with gzip.open(archive,"rt") as f:
        original = json.load(f)
    def differences(prior):
        return sorted(p for p in prior.keys() | tree.keys() if tuple(prior.get(p,())) != tree.get(p))
    original_strict = {p:v for p,v in original["entries"].items() if not Path(p).is_relative_to(VENV)}
    changes = differences(original_strict)
    baseline = OUT/"protected_before_v2.json.gz"
    if not baseline.exists():
        assert start and not changes, changes[:20]
        assert package_snapshot["stub_bytes"] == original["entries"][str(stub)][1] == 452
        assert package_snapshot["stub_sha256"] == "954af1cf45ab82657347f8155fb26eef2ed6996e4a9dda915f9f83186a314cc4"
        data = dict(start=time.time(), entries=tree, openpi=package_snapshot)
        atomic(baseline,gzip.compress(json.dumps(data,separators=(",",":")).encode(),compresslevel=2))
    with gzip.open(baseline,"rt") as f:
        prior = json.load(f)
    changes = sorted(set(changes) | set(differences(prior["entries"])))
    package_changes = [k for k in package_snapshot if package_snapshot[k]!=prior["openpi"][k]]
    other=audit_other_outputs(start)
    changes=sorted(set(changes)|set(other["changed"]))
    result = dict(start_epoch=original["start"], elapsed_s=time.time()-original["start"],
                  audit_v2_epoch=prior["start"], paths=len(tree), distributions=len(packages),
                  other_historical_outputs=other,
                  differences=len(changes)+len(package_changes), changed=changes, openpi_differences=len(package_changes),
                  openpi_changed_fields=package_changes, stub_sha256=package_snapshot["stub_sha256"],
                  stub_bytes=package_snapshot["stub_bytes"], transformers="4.53.2",
                  free_GB=shutil.disk_usage(OUT).free/1e9, allocated_delta_GB=(allocated()-original["allocated"])/1e9)
    write(OUT/"protected_audit.json",result)
    assert not changes and not package_changes and result["free_GB"]>150, result
    return result


def isolate():
    # Some historical modules set the old output directory at import time.
    from guard_adapt import runtime
    from guard_adapt.v3 import seal_v3
    original = runtime.configure_runtime
    def private_runtime():
        runtime.OUTPUT, runtime.RUNTIME = OUT, OUT/"runtime"
        return original()
    runtime.configure_runtime = private_runtime
    private_runtime()
    seal_v3.OUT = OUT
    guard = seal_v3.install()
    assert {k:len(v) for k,v in guard.manifest_rows.items()} == dict(test_sealed=290,noise_sealed=80,sanity_sealed=60)
    assert guard.sealed_hits == 0
    return guard


if __name__ == "__main__":
    import sys
    print(audit("--start" in sys.argv))
