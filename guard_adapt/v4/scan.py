"""One predeclared calibration-only window scan after the initial early channel saturated."""
import fcntl
import numpy as np
from .runtime import OUT,V3,configure,read,write
from .b0_cpu import M0, PHASE, episode, replay, measure
from .monitor import MODELS,fit,scores
from .capability import support
from .stream import immutable
from guard_adapt.v3.baselines import timelydagger_pca as pca
from p2c.common.probes import Readouts

# Structural feasibility on the known [0,1] progress and flatness supports. This
# ranking is evaluated before any call to the held-out loader in this scan.
CRITERION=("Maximize number of attainable 5-step ticks in [25,150]; minimize "
           "fused threshold above the fixed dd threshold to retain original channel sensitivity; "
           "minimize worst-fold observed healthy false-alarm rate; then prefer W=25.")


def with_window(ep,w):
    f=ep["features"].copy()
    t=ep["t"]
    first=max(w,25)//5
    f[:,3]=0.
    flags=[]
    for i in range(first,len(t)):
        flags.append(f[i,0]-f[i-w//5,0]<=.02)
        f[i,3]=sum(flags[-6:])/min(len(flags),6)
    return dict(ep,features=f)


def run_scan():
    guard=configure()
    initial=read(OUT/"b0_calibration.json")
    assert support(initial)["M1"]["eligible_ticks"]==0
    roster=read(PHASE/"splits_v2.json")
    ids=set(sum(initial["folds"],[]))
    eps=[]
    probe=Readouts(M0/"P-Linear.npz")
    for r in sorted(roster["dev_cal"],key=lambda r:r["id"]):
        if r["id"] in ids:
            eps.append(episode(r,"dev_cal",probe,guard))
    assert len(eps)==len(ids)==69 and all(e["success"] for e in eps)
    for fold in initial["folds"]:
        z=[(None,e["z"]) for e in eps if e["id"] not in fold]
        mu,b,_=pca.fit_pca(z)
        for e in eps:
            if e["id"] in fold:
                e["error"]=pca.smooth(pca.errors_by_k(e["z"],mu,b,[226])[226])
    configs={}
    trials=[]
    for w in (20,25,35,45):
        data=[with_window(e,w) for e in eps]
        cfg=fit(data,w)
        for key in ("dd","ratio","dd_ratio60","Bridge-PCA","Elapsed"):
            assert cfg[key]==initial[key],key
        cfg.update({key:initial[key] for key in ("folds","rank","flat_window","smoothing","inner_cdf","outer_cdf","bridge_sha256")})
        configs[w]=cfg
        caps=support(cfg)
        tables=[scores(e["t"],e["features"],e["error"],cfg) for e in data]
        for m in MODELS:
            flags=[bool(np.any(s[m]>cfg[m]["tau"])) for s in tables]
            fprs=[sum(flags[i::5])/len(flags[i::5]) for i in range(5)]
            key=[-caps[m]["eligible_ticks"],max(0.,cfg[m]["tau"]-cfg["dd_ratio60"]["tau"]),max(fprs),abs(w-25)]
            trials.append(dict(model=m,window=w,health_alarms=sum(flags),worst_fold_h_fpr=max(fprs),
                               **caps[m],sort_key=key))
    best=min(t["sort_key"] for t in trials)
    tied=[t for t in trials if t["sort_key"]==best]
    chosen=tied[0]
    w=chosen["window"]
    short=list(dict.fromkeys(t["model"] for t in tied if t["window"]==w))[:2]
    assert chosen["eligible_ticks"]>0
    immutable(OUT/"b0_scan_selection.json",dict(shortlist=short,window=w,source=CRITERION,grid_scans=1,trials=trials,
          fallback_reason="No frozen feature vectors in the 960 historical Dev records. Initial M1 early-channel maximum equals its static threshold."))
    immutable(OUT/"b0_scan_calibration.json",configs[w])
    bridge=pca.Bridge.load()
    held=[]
    for r in roster["old_test_heldout"]:
        ep=with_window(episode(r,"test_heldout",probe,guard),w)
        held.append(replay(ep,bridge,configs[w]))
    initial_metrics=read(OUT/"b0_cpu.json")
    write(OUT/"b0_scan_cpu.json",dict(old_test_heldout=measure(held,configs[w]),history=initial_metrics["history"],shortlist=short,sealed_hits=guard.sealed_hits))
    print(short,w,chosen)

def main():
    configure()
    with (OUT/"b0_scan.lock").open("a+") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if (OUT/"b0_scan_cpu.json").is_file():
            selection=read(OUT/"b0_scan_selection.json")
            assert selection["grid_scans"]==1 and read(OUT/"b0_scan_calibration.json")["window"]==selection["window"]
            print("Reusing committed calibration scan",selection["shortlist"],selection["window"])
            return
        run_scan()

if __name__=="__main__":
    main()
