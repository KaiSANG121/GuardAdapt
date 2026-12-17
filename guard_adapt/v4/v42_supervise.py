"""Detached supervision of the Dev worker with atomic stream recovery."""
import os
import fcntl
import subprocess
import time

from .gpu import LAUNCH
from .runtime import OUT, configure, read
from .supervise import busy
from .runtime import write,disk


def sample():
    path=OUT/"v42_disk_samples.json"
    prior=read(path) if path.exists() else {}
    free=disk()
    write(path,dict(free_bytes=free, minimum_free_bytes=min(free,prior.get("minimum_free_bytes",free)),
                    samples=prior.get("samples",0)+1, utc_epoch=time.time()))


def done():
    lock = OUT/"guardadapt_v4_dev_lock.json"
    gate = OUT/"phase_b_v42_seed0_gate.json"
    return lock.is_file() or (gate.is_file() and not read(gate)["phase_c_released"])


def main():
    os.environ["GUARD_ADAPT_VERSION"]="4.2"
    configure()
    with (OUT/"supervisor.lock").open("a+") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures = 0
        last_state = None
        while busy():
            sample()
            time.sleep(3)
        benchmark = read(OUT/"fast_eval_check.json")
        if benchmark["status"] != "PASS" or benchmark["selected_mode"] not in ("P",):
            raise RuntimeError("The warm 20-episode holdout check did not release the worker")
        while not done():
            sample()
            with (OUT/"v42_gpu.log").open("a") as log:
                worker = subprocess.Popen(["bash",str(LAUNCH),"guard_adapt.v4.v42_gpu"],
                                          stdout=log,stderr=subprocess.STDOUT)
                while worker.poll() is None:
                    sample()
                    time.sleep(10)
            if done() and worker.returncode == 0:
                break
            state = (OUT/"v42_progress.json").read_text() if (OUT/"v42_progress.json").exists() else None
            failures = failures + 1 if state == last_state else 1
            last_state = state
            print("worker exit",worker.returncode,"consecutive attempts at position",failures,flush=True)
            if failures >= 3:
                raise RuntimeError("Persistent worker failure; see v42_gpu.log")
            time.sleep(15)


if __name__ == "__main__":
    main()
