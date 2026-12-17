"""One resident model from invariant checks through the final noisy-controller cell."""
import fcntl
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from guard_adapt import runtime

OLD = runtime.ROOT / "outputs/guard_adapt_gate0"
OUT = runtime.ROOT / "outputs/guard_adapt_diag"
runtime.OUTPUT = OUT
runtime.RUNTIME = OUT / "runtime"


def state(stage, **details):
    from guard_adapt.pilot_data import json_file
    record = dict(pid=os.getpid(), stage=stage, at=time.strftime("%FT%T%z"), **details)
    json_file(OUT / "status.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)


def inventory():
    return {str(f.relative_to(OLD)): [s.st_size, s.st_mtime_ns]
            for f in OLD.rglob("*") if f.is_file() for s in [f.stat()]}


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime.configure_runtime()
    os.chdir(runtime.RUNTIME / "tmp")
    from guard_adapt.pilot_data import json_file
    snapshot = OUT / "overnight_inventory.json"
    before = inventory()
    if snapshot.exists():
        assert json.loads(snapshot.read_text()) == before, "overnight inventory changed"
    else:
        json_file(snapshot, before)
    state("loading_model")
    from guard_adapt.model import ResidentPolicy
    resident = ResidentPolicy()
    state("model_resident")
    while not (OUT / "start").exists():
        time.sleep(2)
    while True:
        try:
            from guard_adapt.diag_lora import DiagPolicy
            from guard_adapt.diag_experiment import run
            resident.__class__ = DiagPolicy
            run(resident, state)
            assert before == inventory(), "overnight output tree changed"
            state("complete", overnight_inventory_unchanged=True, model_loads_in_process=1)
            return
        except Exception:
            error = traceback.format_exc()
        print(error, flush=True)
        state("needs_repair", error=error)
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        ticket = OUT / "retry"
        while not ticket.exists():
            time.sleep(2)
        modules = ticket.read_text().split()
        ticket.unlink()
        importlib.invalidate_caches()
        for name in modules:
            if name in sys.modules:
                importlib.reload(sys.modules[name])


if __name__ == "__main__":
    main()
