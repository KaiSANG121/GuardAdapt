"""Fail-closed development I/O and resource accounting for B0/B1."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path("/home/dky/RoboDojo")
OUT = ROOT / "outputs/guard_adapt_v4/dev_b0_b1"
V3 = ROOT / "outputs/guard_adapt_v3"
PROTOCOL = V3 / "phase3_sealed/phase3_protocol.json"
FLOOR = 150_000_000_000
_guard = _gpu = None
_active = False


def disk():
    free = shutil.disk_usage(OUT).free
    if free <= FLOOR:
        raise RuntimeError(f"Disk safety floor reached: {free} bytes free")
    return free


def _path(name, fd=None):
    if isinstance(name, int):
        return Path(f"/proc/self/fd/{name}").resolve()
    path = Path(os.fsdecode(name))
    if not path.is_absolute() and isinstance(fd, int) and fd >= 0:
        path = Path(f"/proc/self/fd/{fd}").resolve() / path
    return path.resolve()


def protect(event, args):
    if event == "open":
        name, _, flags = args
        operands = [(name, None)]
        writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
    elif event in ("os.listdir", "os.scandir"):
        operands, writing = [(args[0] if args[0] is not None else ".", None)], False
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime", "os.truncate"):
        operands = [(args[0], args[-1] if event != "os.truncate" else None)]
        writing = True
    elif event == "os.rename":
        operands, writing = [(args[0], args[2]), (args[1], args[3])], True
    elif event in ("os.link", "os.symlink"):
        raise PermissionError("Links are disabled during Dev runs")
    else:
        return
    for item, fd in operands:
        p = _path(item, fd)
        if p.is_relative_to(V3) and p.relative_to(V3).parts and p.relative_to(V3).parts[0].startswith("phase3_sealed"):
            if writing or event != "open" or p != PROTOCOL:
                raise PermissionError(f"Sealed evidence is closed: {p}")
        if event == "open" and p == Path("/dev/null") and p.is_char_device():
            continue
        if writing and not p.is_relative_to(OUT):
            raise PermissionError(f"Write outside Dev output: {p}")
        if writing and event not in ("os.remove", "os.rmdir"):
            disk()


def configure():
    global _active, _guard
    if not _active:
        venv=Path("/home/dky/vla-failure-recovery/.venvs/openpi")
        if (Path(sys.executable)!=venv/"bin/python" or Path(sys.prefix)!=venv or
                any(os.environ.get(key)!="1" for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","PYTHONDONTWRITEBYTECODE")) or
                os.environ.get("JAX_PLATFORMS")!="cpu"):
            raise RuntimeError("The original offline phase3/run.sh interpreter is required")
        if not __debug__ or not sys.dont_write_bytecode or OUT.resolve() != OUT:
            raise RuntimeError("Use the offline phase3/run.sh launcher and a physical Dev root")
        disk()
        sys.addaudithook(protect)
        original_open=os.open
        def checked_open(path,flags,mode=0o777,*,dir_fd=None):
            if dir_fd is not None and not os.path.isabs(path):
                path=os.path.join(f"/proc/self/fd/{dir_fd}",os.fsdecode(path))
                dir_fd=None
            return original_open(path,flags,mode,dir_fd=dir_fd)
        os.open=checked_open
        _active = True
        from guard_adapt.v3 import seal_v3
        seal_v3.OUT = OUT
        _guard = seal_v3.install()
        assert {k:len(v) for k,v in _guard.manifest_rows.items()} == dict(test_sealed=290,noise_sealed=80,sanity_sealed=60)
    if _guard.sealed_hits:
        raise RuntimeError("Production seal denial recorded")
    return _guard


def gpu_lock():
    global _gpu
    configure()
    if _gpu is None:
        handle = (OUT / "gpu.lock").open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                           "--format=csv,noheader,nounits"], text=True).strip()
            if pids:
                raise RuntimeError(f"GPU busy: {pids}")
        except BaseException:
            handle.close()
            raise
        import time
        details=subprocess.check_output(["nvidia-smi","--query-gpu=name,uuid,driver_version","--format=csv,noheader"],text=True).strip()
        receipt_name = "v42_gpu_sessions.jsonl" if os.environ.get("GUARD_ADAPT_VERSION") == "4.2" else "gpu_sessions.jsonl"
        with (OUT/receipt_name).open("a") as receipt:
            receipt.write(json.dumps(dict(utc_epoch=time.time(),pid=os.getpid(),exclusive_lock=True,compute_pids=[],device=details,free_bytes=disk()))+"\n")
            receipt.flush()
            os.fsync(receipt.fileno())
        _gpu = handle


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    from guard_adapt.v3.inventory_v3 import atomic
    data = value.encode() if isinstance(value,str) else (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()
    if disk()-len(data) <= FLOOR:
        raise RuntimeError("Insufficient disk for atomic commit")
    atomic(path, data)


def progress(event, *, progress_file="progress.json", **details):
    guard = configure()
    free = disk()
    path = OUT / progress_file
    prior = read(path) if path.exists() else {}
    write(path, dict(event=event, sealed_hits=guard.sealed_hits, free_bytes=free,
                     minimum_free_bytes=min(prior.get("minimum_free_bytes",free),free), **details))
    print(event, details, flush=True)
