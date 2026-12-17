"""Keep the development job and both simulator generations within the dev output tree."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path("/home/dky/RoboDojo")
DEV = ROOT / "outputs/guard_adapt_v3/phase3_fair_dev"
_lock = None
_guard = None
_bound = False


def isolate_io():
    global _bound
    if _bound:
        return
    old = str(DEV.parent / "phase3_sealed")
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    def protect(event, args):
        if event == "open":
            items = [args[0]]
            writing = bool(args[2] & write_flags)
        elif event in ("os.scandir", "os.listdir"):
            items, writing = [args[0]], False
        elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime"):
            items, writing = [args[0]], True
        elif event in ("os.rename", "os.link"):
            items, writing = args[:2], True
        else:
            return
        for item in items:
            if not isinstance(item, (bytes, str, os.PathLike)):
                continue
            path = os.path.abspath(os.fsdecode(item))
            if path.startswith(old + "/") or path == old or path.startswith(old + "_fair/") or path == old + "_fair":
                raise PermissionError(f"Dev cannot open Phase 3 sealed evidence: {path}")
            if writing and path.startswith(str(ROOT) + "/") and path != str(DEV) and not path.startswith(str(DEV) + "/"):
                raise PermissionError(f"Dev write outside phase3_fair_dev: {path}")
    sys.addaudithook(protect)
    _bound = True


def simulator():
    from guard_adapt.v3 import seal_v3, sim_v3
    from guard_adapt import env_loader
    isolate_io()
    seal_v3.OUT = sim_v3.OUT = DEV
    sim_v3.configure()
    class Worker:
        TimeoutExpired = subprocess.TimeoutExpired
        @staticmethod
        def Popen(args, **kwargs):
            argv = list(args)
            i = argv.index("-m") + 1
            assert argv[i] == "guard_adapt.env_loader"
            argv[i] = "guard_adapt.v3.phase3_fair.dev_runtime"
            return subprocess.Popen(argv, **kwargs)
    env_loader.OUT = DEV
    env_loader.subprocess = Worker
    return seal_v3.install()


def configure():
    global _guard, _lock
    if _guard is not None:
        return _guard
    if not __debug__:
        raise RuntimeError("Development requires enabled assertions")
    DEV.mkdir(parents=True, exist_ok=True)
    isolate_io()
    _lock = (DEV / "gpu.lock").open("a+")
    fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    assert not busy, f"GPU already in use by {busy}"
    from guard_adapt import runtime
    original = runtime.configure_runtime
    def private_runtime():
        runtime.OUTPUT, runtime.RUNTIME = DEV, DEV / "runtime"
        return original()
    runtime.configure_runtime = private_runtime
    private_runtime()
    _guard = simulator()
    assert {k: len(v) for k,v in _guard.manifest_rows.items()} == dict(test_sealed=290,noise_sealed=80,sanity_sealed=60)
    from guard_adapt.v3 import paired_v3, paired_eval
    from guard_adapt.v3.baselines import online
    from guard_adapt import screen_shifts_and_probe
    paired_v3.OUT = paired_eval.OUT = online.OUT = screen_shifts_and_probe.OUT = DEV
    runtime.OUTPUT, runtime.RUNTIME = DEV, DEV / "runtime"
    assert _guard.sealed_hits == 0
    progress("dev_runtime_ready")
    return _guard


def progress(event, **details):
    from guard_adapt.v3.phase3.phase3_seal import write
    from guard_adapt.v3.seal_v3 import SealV3
    free = shutil.disk_usage(DEV).free / 1e9
    assert free > 150 and SealV3.from_disk().sealed_hits == 0
    path = DEV / "progress.json"
    previous = json.loads(path.read_bytes()) if path.exists() else {}
    stamp = time.strftime("%F %T %Z")
    status = dict(event=event, time=stamp, pid=os.getpid(), details=details, free_GB=free,
                  min_free_GB=min(free,previous.get("min_free_GB",free)), sealed_hits=0)
    write(path,status)
    notes = json.dumps(details, ensure_ascii=False, default=str)
    write(DEV / "PROGRESS.md", (f"# GuardAdapt Phase 3 · 开发集\n\n{stamp} · {event}\n\n"
          f"{notes}\n\nSealV3 命中 0。剩余磁盘 {free:.2f} GB，最低 {status['min_free_GB']:.2f} GB。\n").encode())
    print(stamp, event, notes, flush=True)


if __name__ == "__main__":
    simulator()
    from guard_adapt.v3.sim_v3 import serve
    serve()
