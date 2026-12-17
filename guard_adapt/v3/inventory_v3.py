"""Compare path type, size and modification time without opening protected payloads."""
import gzip
import hashlib
import json
import os
import stat
import time
from pathlib import Path

ROOT = Path("/home/dky/RoboDojo")
V3 = ROOT / "outputs/guard_adapt_v3"
OUT = V3 / "overnight_p1_p2a"
PROTECTED = ("libero_probe", "outputs/guard_adapt_gate0", "outputs/guard_adapt_diag",
             "outputs/guard_adapt_diag_e", "outputs/p2c_gate_a/phase0/splits_v2.json")

def items():
    def item(p):
        s = p.lstat()
        return [s.st_mode, s.st_size, s.st_mtime_ns]
    paths = {}
    for name in (*PROTECTED, "guard_adapt"):
        path = ROOT / name
        assert path.exists(), path
        if name != "guard_adapt":
            paths[name] = item(path)
        if not path.is_dir():
            continue
        for parent, dirs, files in os.walk(path):
            if name == "guard_adapt":
                if Path(parent) == path and "v3" in dirs:
                    dirs.remove("v3")
                names = [f for f in files if f.endswith(".py")]
            else:
                names = dirs + files
            for f in names:
                p = Path(parent) / f
                paths[str(p.relative_to(ROOT))] = item(p)
    return paths

def bytes_used():
    result = 0
    for base in (V3, ROOT/"guard_adapt/v3"):
        if base.is_dir():
            for p in [base, *base.rglob("*")]:
                try:
                    result += p.lstat().st_blocks * 512
                except FileNotFoundError:
                    pass
    return result

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def write(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())

def inventory(start=False):
    path = OUT / "protected_before.json.gz"
    snap = items()
    if not path.exists():
        if not start:
            raise RuntimeError("Missing preflight inventory")
        before = bytes_used()
        payload = dict(start_epoch=time.time(), before_bytes=before, entries=snap)
        atomic(path, gzip.compress(json.dumps(payload, separators=(",",":")).encode(), compresslevel=3))
    prior = json.loads(gzip.decompress(path.read_bytes()))
    changed = [k for k in sorted(prior["entries"].keys() | snap.keys()) if prior["entries"].get(k) != snap.get(k)]
    result = dict(start_epoch=prior["start_epoch"], checked_epoch=time.time(), paths=len(snap),
                  differences=len(changed), changed=changed, protected=list(PROTECTED)+["guard_adapt/**/*.py excluding v3"],
                  allocated_delta_bytes=bytes_used()-prior["before_bytes"])
    write(OUT/"protected_audit.json", result)
    if changed:
        raise RuntimeError(f"Protected changes: {len(changed)} {changed[:4]}")
    return result

if __name__ == "__main__":
    import sys
    print(inventory(start="--start" in sys.argv), flush=True)
