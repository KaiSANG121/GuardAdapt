"""Start the resident policy and both generations of isolated simulation workers."""
import os
from functools import lru_cache
import subprocess
import sys
from .runtime import ROOT, OUT, configure, gpu_lock

LAUNCH = ROOT/"guard_adapt/v3/phase3/run.sh"


def renderer():
    from guard_adapt import env_loader
    from guard_adapt.v3 import sim_v3
    sim_v3.OUT = OUT
    sim_v3.configure()
    env_loader.OUT = OUT
    class Worker:
        TimeoutExpired = subprocess.TimeoutExpired

        @staticmethod
        def Popen(argv, **kwargs):
            pos = argv.index("-m")
            assert argv[pos+1]=="guard_adapt.env_loader"
            kwargs["env"]["GUARD_V4_SIM_PATH"] = kwargs["env"]["PYTHONPATH"]
            return subprocess.Popen(["bash",str(LAUNCH),"guard_adapt.v4.gpu",*argv[pos+2:]],**kwargs)
    env_loader.subprocess = Worker


def initialize():
    gpu_lock()
    from guard_adapt import runtime
    runtime.OUTPUT, runtime.RUNTIME = OUT, OUT/"runtime"
    runtime.configure_runtime()
    # Avoid library caches choosing a historical directory or a system temp root.
    os.environ["TORCH_EXTENSIONS_DIR"] = str(OUT/"runtime/torch_extensions")
    os.environ["TORCHINDUCTOR_FORCE_DISABLE_CACHES"]="1"
    renderer()
    from guard_adapt import screen_shifts_and_probe as screening
    from guard_adapt.v3 import paired_v3, paired_eval
    from guard_adapt.v3.baselines import online
    screening.OUT = paired_v3.OUT = paired_eval.OUT = online.OUT = OUT


@lru_cache(maxsize=1)
def resident_policy():
    initialize()
    from guard_adapt.v3.merged_lora import MergedPolicy
    return MergedPolicy()

def worker():
    os.environ["PYTHONPATH"] = os.environ["GUARD_V4_SIM_PATH"]
    paths = os.environ["GUARD_V4_SIM_PATH"].split(os.pathsep)
    sim_lib = ROOT/"libero_probe/sim_env/lib/python3.11/site-packages"
    sys.path[:0] = [*paths,str(sim_lib)]
    os.chdir(os.environ["TMPDIR"])
    configure()
    renderer()
    from guard_adapt.v3.sim_v3 import serve
    serve()

if __name__=="__main__":
    worker()
