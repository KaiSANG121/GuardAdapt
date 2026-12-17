"""Run both renderer generations against Phase 2B's runtime and seal ledger."""
import subprocess
import sys
from .phase2b_paths import OUT
from guard_adapt.v3 import seal_v3, sim_v3

def configure():
    sim_v3.OUT = seal_v3.OUT = OUT
    sim_v3.configure()
    from guard_adapt import env_loader
    class Worker:
        TimeoutExpired = subprocess.TimeoutExpired
        @staticmethod
        def Popen(args, **kwargs):
            args = list(args)
            i = args.index("-m")+1
            assert args[i] == "guard_adapt.env_loader"
            args[i] = __spec__.name
            return subprocess.Popen(args, **kwargs)
    env_loader.subprocess = Worker

if __name__ == "__main__":
    configure()
    sim_v3.serve()
