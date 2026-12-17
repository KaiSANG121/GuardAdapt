"""Compare protected trees and the exact Phase 2B Python distribution snapshot."""
import gzip
import os
import time
from importlib import metadata
from pathlib import Path
from .phase3_seal import B2, CODE, OUT, OUTPUTS, ROOT, STUB, V3, encoded, fingerprints, read, sha, write

def walk(roots):
    def onerror(exc):
        raise exc
    for path in roots:
        yield path
        if path.is_dir() and not path.is_symlink():
            for parent,dirs,files in os.walk(path,onerror=onerror):
                for name in dirs+files:
                    yield Path(parent)/name

def disk():
    return sum(p.lstat().st_blocks*512 for p in walk([p for p in (OUT,CODE) if p.exists()]))

def scan():
    roots=[p for p in OUTPUTS.iterdir() if p!=V3]+[p for p in V3.iterdir() if p!=OUT]
    roots += [ROOT/"libero_probe",ROOT/"guard_adapt/v3/baselines",*(ROOT/"guard_adapt").glob("*.py"),*(ROOT/"guard_adapt/v3").glob("*.py")]
    tree={}
    for p in walk(roots):
        s=p.lstat()
        tree[str(p)]=[s.st_mode,s.st_size,s.st_mtime_ns]
    return tree

def packages():
    site=Path("/home/dky/vla-failure-recovery/.venvs/openpi/lib/python3.11/site-packages")
    stub=site/"numpydantic/ndarray.pyi"
    items=sorted([d.metadata["Name"],d.version,sha((d.read_text("METADATA") or d.read_text("PKG-INFO") or "").encode())]
                 for d in metadata.distributions(path=[str(site)]))
    return dict(packages=items,stub_sha256=sha(stub.read_bytes()),stub_bytes=stub.stat().st_size)

def audit(stage):
    import json,shutil
    start=time.time()
    fingerprints()
    before=OUT/"protected_before.json.gz"
    current=scan()
    package=packages()
    with gzip.open(B2/"protected_before_v2.json.gz","rt") as f:
        prior=json.load(f)
    strict=[k for k,v in prior["entries"].items() if current.get(k)!=v]
    strict_roots=[str(ROOT/"libero_probe"),*(str(OUTPUTS/k) for k in ("guard_adapt_gate0","guard_adapt_diag","guard_adapt_diag_e")),
                  str(V3/"overnight_p1_p2a"),str(V3/"sealed_manifests")]
    def under(k, roots):
        return any(k==p or k.startswith(p+"/") for p in roots)
    strict.extend(k for k in current.keys()-prior["entries"].keys() if under(k,strict_roots) or Path(k).parent==ROOT/"guard_adapt" and k.endswith(".py"))
    with gzip.open(B2/"historical_outputs_before.json.gz","rt") as f:
        others=json.load(f)
    strict.extend(k for k,v in others["entries"].items() if current.get(k,[])[1:]!=v)
    strict.extend(k for k in current.keys()-others["entries"].keys() if under(k,others["roots"]))
    open_diff=[k for k in package if package[k]!=prior["openpi"][k]]
    assert len(package["packages"])==202 and package["stub_bytes"]==452 and package["stub_sha256"]==STUB
    if before.exists():
        with gzip.open(before,"rt") as f:
            saved=json.load(f)
        changes=[k for k in saved["entries"].keys()|current.keys() if current.get(k)!=saved["entries"].get(k)]
    else:
        assert stage=="pre"
        changes=[]
        saved=dict(start=start,allocated_bytes=0,entries=current)
        if not strict and not open_diff:
            write(before,gzip.compress(json.dumps(saved,separators=(",",":")).encode(),compresslevel=1,mtime=0),once=True)
    result=dict(stage=stage,paths=len(current),start_epoch=saved["start"],elapsed_s=time.time()-saved["start"],
                historical_differences=sorted(set(strict)),phase3_differences=changes,openpi_changes=open_diff,
                differences=len(set(strict+changes))+len(open_diff),distributions=len(package["packages"]),
                openpi_manifest_sha256=sha(encoded(package)),stub_bytes=452,stub_sha256=STUB,free_GB=shutil.disk_usage(OUT).free/1e9,
                allocated_GB=disk()/1e9)
    path=OUT/f"audit_{stage}.json"
    if stage!="pre" or not path.exists():
        write(path,result)
    assert result["differences"]==0 and result["free_GB"]>150,result
    return result

if __name__=="__main__":
    import sys
    print(audit(sys.argv[1]),flush=True)
