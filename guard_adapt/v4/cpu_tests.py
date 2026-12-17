"""Run actual CPU invariants in the same audited interpreter as the experiments."""
from .runtime import configure,OUT,write,read

def main():
    configure()
    from . import test_v4_invariants as tests
    passed={}
    for name in ("test_filtered_costs_and_fallback_boundaries","test_aci_feedback_bounds","test_seal_and_writes","test_decision_pairing_and_ratio"):
        getattr(tests,name)()
        passed[name]="PASS"
    from .monitor import MODELS
    from .deployment import PublicChannels,raw,inner,cdf
    from .monitor import scores
    import numpy as np
    cfg=read(OUT/"b0_scan_calibration.json") if (OUT/"b0_scan_calibration.json").exists() else read(OUT/"b0_calibration.json")
    t=np.arange(0,160,5)
    state=np.linspace(0,1,len(t)*8).reshape(-1,8)
    progress=np.linspace(.05,.65,len(t))
    monitor=PublicChannels()
    features=np.asarray([monitor.step(int(k),p,x) for k,p,x in zip(t,progress,state)])
    error=np.linspace(30.,92.,len(t))
    all_scores=scores(t,features,error,cfg)
    for i,k in enumerate(t):
        local=raw(t[i:i+1],features[i:i+1],cfg)
        for name in MODELS:
            dd=max(cdf(local["dd"],cfg["dd"])[0],cdf(local["ratio"],cfg["ratio"])[0])
            observed=max(dd,cdf(inner(local,error[i:i+1],cfg,name)[0],cfg[name]["early_peaks"])) if k>=25 else dd
            assert observed==all_scores[name][i]
    passed["offline_online_prefix_parity"]="PASS"
    write(OUT/"cpu_invariants.json",passed)
    print(passed)

if __name__=="__main__":
    main()
