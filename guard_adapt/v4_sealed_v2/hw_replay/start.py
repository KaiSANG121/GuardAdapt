"""Start the checked hardware run when shared GPU admission succeeds and record its first three minutes."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from ..runtime import LAUNCH, OUT, isolate, read, write
from .amendment import CHECK
from .runtime_patch import NVIDIA, SOFTWARE, apply, gpu_availability


def compute_processes():
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True)
    rows = []
    for line in raw.splitlines():
        pid, memory = (part.strip() for part in line.split(",", 1))
        proc = Path("/proc") / pid
        try:
            uid = proc.stat().st_uid
        except FileNotFoundError:
            uid = None
        rows.append(dict(pid=int(pid), uid=uid, used_mib=int(memory) if memory.isdecimal() else None))
    return rows


def production_processes():
    sims, workers = {}, []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != os.getuid():
                continue
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"-m" not in args:
                continue
            name = args[args.index(b"-m")+1].decode()
            if name == __package__+".driver" and b"worker" in args:
                workers.append(int(proc.name))
            if name != __package__+".simulator":
                continue
            env = dict(v.split(b"=",1) for v in (proc/"environ").read_bytes().split(b"\0") if b"=" in v)
            threads = subprocess.check_output(["ps", "-L", "-p", proc.name, "-o", "comm="], text=True).splitlines()
            sims[proc.name] = {
                "role": args[-2].decode(),
                "environment": {k:env.get(k.encode(), b"").decode() for k in NVIDIA},
                "software_variables": [k for k in SOFTWARE if k.encode() in env],
                "llvmpipe_threads": [t.strip() for t in threads if "llvmpipe" in t.casefold()],
                "thread_count": len(threads),
            }
        except (FileNotFoundError, ProcessLookupError, PermissionError, subprocess.CalledProcessError):
            continue
    return workers, sims


def snapshot(start):
    fields = "index,name,utilization.gpu,memory.used,memory.total,power.draw"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"], text=True).strip()
    workers, sims = production_processes()
    apps = compute_processes()
    folder = OUT/"base"
    counts = {p.name:len(list(p.glob("episode-*.json"))) for p in sorted(folder.glob("*")) if p.is_dir()}
    resources = OUT/"resources.json"
    timing = []
    path = OUT/"worker.log"
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            for label in ("base_queue_start", "base_queue_done"):
                if line.startswith(label+" "):
                    timing.append({"event":label, **json.loads(line.split(" ", 1)[1])})
    return dict(epoch=time.time(), elapsed_s=time.monotonic()-start, gpu=gpu, gpu_fields=fields,
                compute_pids=[p["pid"] for p in apps], compute_processes=apps, worker_pids=workers, simulators=sims, queue_counts=counts,
                queue_timing=timing, resources=read(resources) if resources.is_file() else None)


def main():
    apply()
    isolate()
    with (OUT/"hw_launch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = ET.parse(OUT/"s2_hw_preflight_tests.xml").getroot().find("testsuite")
        assert int(suite.get("tests")) >= 3 and all(int(suite.get(k)) == 0 for k in ("errors","failures","skipped"))
        if not CHECK.is_file():
            waiting = None
            while True:
                availability = gpu_availability()
                if not availability["ready"]:
                    reason = (availability["own_other_pids"], availability["free_mib"] < availability["min_free_mib"])
                    if reason != waiting:
                        print("Waiting for shared GPU admission", availability, flush=True)
                    waiting = reason
                    time.sleep(5)
                    continue
                print("Shared GPU available for hardware preflight", availability, flush=True)
                result = subprocess.run(["bash", str(LAUNCH), __package__+".check"])
                if result.returncode == 75:
                    time.sleep(5)
                    continue
                result.check_returncode()
                break
        subprocess.run(["bash", str(LAUNCH), __package__+".amendment"], check=True)
        with (OUT/"hw_supervise.log").open("a") as log:
            child = subprocess.Popen(["bash", str(LAUNCH), __package__+".driver", "supervise"],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        print("Supervisor dispatched", child.pid, time.time(), flush=True)


def observe(supervisor, worker):
    apply()
    isolate()
    start = time.monotonic()
    samples = []
    for delay in (0, 15, 30, 60, 90, 120, 150, 175):
        time.sleep(max(0, start+delay-time.monotonic()))
        samples.append(snapshot(start))
        present = worker in samples[-1]["worker_pids"]
        write(OUT/"hw_startup_acceptance.json",
              dict(supervisor_pid=supervisor, worker_pid=worker, worker_present=present, samples=samples))
        if delay and not present:
            raise RuntimeError("Worker exited during the startup measurement")
    print("Startup measurement finished", time.time(), flush=True)



if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "observe":
        observe(int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
