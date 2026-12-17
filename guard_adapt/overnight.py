"""Run the experimental stages sequentially in a single CUDA policy process."""
import fcntl
import importlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import gc
from guard_adapt.runtime import ROOT, OUTPUT, configure_runtime

CODE = ROOT / "guard_adapt"

def state(stage, status, **detail):
    out = {"stage":stage, "status":status, "pid":os.getpid(), "at":time.strftime("%FT%T%z"), **detail}
    tmp = OUTPUT / "overnight_status.tmp"
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    os.replace(tmp, OUTPUT / "overnight_status.json")
    print(out, flush=True)


def ready(tag):
    while not (CODE / (tag + ".ready")).exists():
        time.sleep(3)


def retry(stage, fn, policy):
    while True:
        try:
            state(stage, "running")
            return fn()
        except Exception:
            error = traceback.format_exc()
        print(error, flush=True)
        state(stage, "needs_repair", error=error)
        # Release failed stacks and wait for a diagnosed source repair before retry.
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        ticket = OUTPUT / ("retry_" + stage)
        while not ticket.exists():
            time.sleep(3)
        modules = ticket.read_text().strip().split()
        ticket.unlink()
        importlib.invalidate_caches()
        for name in modules:
            if name in sys.modules:
                mod = importlib.reload(sys.modules[name])
                if name == "guard_adapt.model":
                    policy.__class__ = mod.ResidentPolicy
                    mod.get_model = lambda: policy


def main():
    configure_runtime()
    lock = (OUTPUT / "overnight.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert (OUTPUT / "gate0a_v2_report.json").is_file()
    os.chdir(OUTPUT / "runtime/tmp")
    state("step1","loading_model")
    from guard_adapt.model import get_model
    policy = get_model()
    state("step1","resident")
    ready("screen")
    def screen():
        from guard_adapt.screen_shifts_and_probe import run_screen
        return run_screen(policy)
    retry("step1", screen, policy)
    ready("invariants")
    def tests():
        import pytest
        from guard_adapt import model
        assert model.get_model() is policy
        # Pytest's default plugin autoload can pull in unrelated CUDA stacks.
        os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
        code = pytest.main(["-p", "no:cacheprovider", "-v", "-s",
                            "--rootdir",str(CODE), "--junitxml",str(OUTPUT/"step2_junit.xml"),
                            str(CODE/"tests/test_gate0_invariants.py")])
        if code:
            if (OUTPUT/"step2_final_block").exists():
                from guard_adapt.pilot_metrics import write_reports
                write_reports([], blocked=f"Step 2 pytest exit {int(code)} after repair")
                state("step2","blocked", exit_code=int(code))
                sys.exit(int(code))
            raise RuntimeError(f"Step 2 pytest exit {int(code)}")
    retry("step2",tests,policy)
    ready("gate0b")
    def pilot():
        from guard_adapt.gate0b_online_lora_pilot import run
        return run(policy, state)
    retry("gate0b",pilot,policy)
    state("overnight","complete")


if __name__ == "__main__":
    main()

