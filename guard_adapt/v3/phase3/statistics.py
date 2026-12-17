from collections import defaultdict
from statistics import median
from guard_adapt.v3.monitor_v3 import auroc,mcnemar,proportion,threshold

def sr(rows):
    return proportion(sum(r["success"] for r in rows),len(rows))

def paired(rows,control):
    def index(data):
        m={(r["instance_id"],r["pair_seed"]):r["success"] for r in data}
        assert len(m)==len(data)
        return m
    a,b=index(rows),index(control)
    assert a.keys()==b.keys()
    return mcnemar([b[k] for k in a],list(a.values()))

def monitoring(rows,p,methods=("dd","aci","elapsed","bridge")):
    from guard_adapt.gate0a_v2 import selected_config
    cfg=selected_config()
    locks=p["monitor_locks"]
    result={}
    durations=[r["steps"] for r in rows if r["success"]]
    cut=median(durations) if durations else None
    for method in methods:
        result[method]={"t_cut":cut}
        for name,stop in (("full",None),("same_window",cut)):
            if name=="same_window" and stop is None:
                result[method][name]=None
                continue
            alpha=cfg["alpha"]
            healthy,fail,det=[],[],[]
            false=0
            for r in rows:
                field="dd" if method in ("dd","aci") else "bridge"
                if method=="elapsed":
                    tau=locks["elapsed_threshold"]
                    peak=r["steps"] if stop is None else min(stop,r["steps"])
                    ticks=[t for t in r["t"] if stop is None or t<stop]
                    fired=next((t for t in ticks if t>tau),None)
                else:
                    tau=threshold(cfg["risk_reference"],alpha) if method=="aci" else (
                        r.get("gate_tau",locks["bridge_threshold"]) if method=="active_bridge" else
                        locks["bridge_threshold"] if method=="bridge" else locks["dd_threshold"])
                    trace=[(t,s) for t,s in zip(r["t"],r[field],strict=True) if stop is None or t<stop]
                    peak=max(s for t,s in trace)
                    fired=next((t for t,s in trace if s>tau),None)
                if r["success"]:
                    healthy.append(peak)
                    false+=fired is not None
                    if method=="aci":
                        alpha+=.015*(cfg["alpha"]-int(fired is not None))
                else:
                    fail.append(peak)
                    if fired is not None:
                        det.append(fired)
            result[method][name]=dict(auroc=auroc(fail,healthy),recall=proportion(len(det),len(fail)),
                                      h_fpr=proportion(false,len(healthy)),median_t_star=median(det) if det else None)
    return result

def frozen_report(p,rows):
    assert len(rows)==505 and all(r["instance"]==s for r,s in zip(rows,p["original"]+p["extra"],strict=True))
    families=defaultdict(list)
    for r in rows[:430]:
        families[r["instance"]["perturbation_type"]].append(r)
    assert {k:len(v) for k,v in families.items()}==dict(camera=100,init_state=80,layout=80,noise=80,light=30,background=30,clean=30)
    return dict(n_original=430,n_additional_camera=75,n_base=505,
                strata={k:dict(sr=sr(v),monitors=monitoring(v,p)) for k,v in {**families,"all":rows[:430]}.items()},
                scope="InitState and Layout are frozen policy and monitor audits. Human rescue adaptation for robot initial-state shifts is deferred to Phase 4.",
                episodes=[{k:r[k] for k in ("instance_id","pair_seed","steps","success")} for r in rows])
