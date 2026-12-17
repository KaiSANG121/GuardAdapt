from .runtime import configure,OUT,read
from .stream import plans
from .prior_baselines import lookup

def main():
    configure()
    from guard_adapt.v3.monitor_v3 import GROUPS
    folds=plans()
    for group in GROUPS:
        from guard_adapt.v3 import paired_v3 as pv
        from guard_adapt.v3 import paired_eval as pe
        from .stream import outcomes
        ref={c:outcomes(pe.ordered_history(p,folds[group][c])) for c,p in zip(("main","clean"),pv._hist_eval_paths(group,"Base",0))}
        for seed in (1,2):
            value=lookup(group,seed,folds[group],ref)
            print(group,seed,value["bill"] if value else "new run required")

if __name__=="__main__":
    # The policy helpers import torch and configure a runtime, even for metadata reads.
    # Route that initialization to the Dev root before importing them.
    configure()
    from guard_adapt import runtime
    runtime.OUTPUT,runtime.RUNTIME=OUT,OUT/"runtime"
    runtime.configure_runtime()
    main()
