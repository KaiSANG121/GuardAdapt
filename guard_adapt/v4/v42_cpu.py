"""Fit the eight prespecified candidates on Dev calibration only, then replay the locked monitor."""
import fcntl
from itertools import product
from pathlib import Path
import numpy as np
from guard_adapt.v3.baselines import timelydagger_pca as pca
from guard_adapt.v3.monitor_v3 import threshold
from p2c.common.probes import Readouts
from .b0_cpu import M0, PHASE, episode, measure
from .eguard import dd_channel
from .eguard_calibrate import load_dev, oos_residuals
from .ng_eguard import early, match_quantiles, scores
from .monitor import cdf
from .stream import immutable, hashfile
from .runtime import OUT,V3,configure,read,write

SEL=OUT/"b0_v42_selection.json"
CAL=OUT/"b0_v42_calibration.json"
REPORT=OUT/"b0_v42_cpu.json"
MD=OUT/"B0_V42_CPU.md"
GRID=[dict(rho=r,lam=l,t0=t) for r,l,t in product((.20,.25),(0.,1.),(45,50))]
LIMITS=(("cut","recall",">=",.60),("full","recall",">=",.86),("full","median_t_star","<=",180),
        ("full","h_fpr","<=",.10),("full","clean_h_fpr","<=",.05),("full","auroc",">=",.96))


def prepare(eps, train, errors):
    data=[eps[i] for i in train]
    cfg={name:sorted(float(e["features"][:,j].max()) for e in data) for j,name in ((1,"dd"),(2,"ratio"))}
    cfg["error"]=np.sort(np.concatenate([errors[i] for i in train])).tolist()
    raws=[dd_channel(e["features"],cfg) for e in eps]
    cfg["dd_peaks"]=sorted(float(raws[i].max()) for i in train)
    gains=[e["features"][:,0]-float(e["features"][:3,0].min()) for e in data]
    curves={rho:[float(np.quantile([g[j] for g in gains if len(g)>j],rho))
                 for j in range(max(map(len,gains)))] for rho in (.20,.25)}
    ranks=[cdf(errors[i],cfg["error"]) for i in range(len(eps))]
    return cfg, raws, curves, ranks


def fit(eps,train,prep,params):
    base,raws,curves,ranks=prep
    cfg=dict(base,params=params,gain_q=curves[params["rho"]],window=25,alpha=.15)
    peaks=[float(early(e["t"],e["features"][:,0],r,cfg["gain_q"],params).max()) for e,r in zip(eps,ranks,strict=True)]
    cfg["early_peaks"]=sorted(peaks[i] for i in train)
    em=match_quantiles(peaks,cfg["early_peaks"],cfg["dd_peaks"])
    joint=np.maximum([float(raw.max()) for raw in raws],em)
    reference=sorted(float(joint[i]) for i in train)
    name="NG2" if params["lam"] else "NG1"
    cfg.update(selected=name)
    cfg[name]=dict(reference=reference,tau=threshold(reference,.15))
    cfg["dd_ratio60"]=dict(reference=cfg["dd_peaks"],tau=threshold(cfg["dd_peaks"],.15))
    return cfg,joint,em


def synthetic(cfg):
    t=np.arange(0,520,5)
    v=early(t,np.full(len(t),.58),np.full(len(t),.80),cfg["gain_q"],cfg["params"])
    em=match_quantiles(v,cfg["early_peaks"],cfg["dd_peaks"])
    alarms=t[em>cfg[cfg["selected"]]["tau"]]
    return int(alarms[0]) if len(alarms) else None


def freeze(guard):
    if SEL.exists():
        selection=read(SEL)
        if selection["selected"]:
            assert hashfile(CAL)==selection["calibration_sha256"]
        return selection
    eps=load_dev(guard)
    folds=[[e["id"] for e in eps[f::5]] for f in range(5)]
    assert folds==read(OUT/"b0_calibration.json")["folds"]
    full,inner=oos_residuals(eps)
    trials=[dict(params=p,folds=[]) for p in GRID]
    for f in range(5):
        val=list(range(f,len(eps),5))
        train=sorted(inner[f])
        assert set(train)==set(range(69))-set(val)
        prepared=prepare(eps,train,inner[f] | {i:full[i] for i in val})
        for trial in trials:
            cfg,joint,em=fit(eps,train,prepared,trial["params"])
            tau=cfg[cfg["selected"]]["tau"]
            trial["folds"].append(dict(healthy=len(val),clean=sum(eps[i]["clean"] for i in val),
                    alarms=[eps[i]["id"] for i in val if joint[i]>tau],
                    early_clean_alarms=[eps[i]["id"] for i in val if eps[i]["clean"] and em[i]>tau],
                    tau=tau,synthetic_first=synthetic(cfg)))
    indices=list(range(69))
    prepared=prepare(eps,indices,full)
    configs=[]
    for trial in trials:
        cfg,_,_=fit(eps,indices,prepared,trial["params"])
        configs.append(cfg)
        fa=sum(len(f["alarms"]) for f in trial["folds"])
        ec=sum(len(f["early_clean_alarms"]) for f in trial["folds"])
        first=synthetic(cfg)
        trial.update(name=cfg["selected"],alarms=fa,early_clean_alarms=ec,h_fpr=fa/69,synthetic_first=first,
                     eligible=fa/69<=.16 and ec==0 and first is not None and first<=85)
        assert sum(f["healthy"] for f in trial["folds"])==69 and sum(f["clean"] for f in trial["folds"])==19
    eligible=[i for i,tr in enumerate(trials) if tr["eligible"]]
    def priority(i):
        p=trials[i]["params"]
        return (p["lam"]==1.,p["rho"]==.25,p["t0"]==50)
    chosen=max(eligible,key=priority) if eligible else None
    selection=dict(selected=None,trials=trials,folds=folds,eligible=len(eligible),heldout_reads_during_selection=0,
                   criterion="Pooled five-fold healthy FPR <= .16, zero early-only clean alarms at fold joint tau, synthetic first <=85 on the 69-episode fit. Among feasible candidates prefer NG2, rho=.25, t0=50.",
                   provenance="Prior Dev comparisons informed the requested design. These 155 episodes have previously been examined.",
                   source_sha256={p.name:hashfile(p) for p in (Path(__file__),Path(__file__).with_name("ng_eguard.py"))},
                   sealed_hits=guard.sealed_hits)
    if chosen is not None:
        cfg=configs[chosen]
        cfg.update(folds=folds,bridge_sha256=hashfile(V3/"phase2b_baselines/bridge_pca.npz"),rank=226,
                   error_smoothing=3,sealed_hits=guard.sealed_hits)
        immutable(CAL,cfg)
        selection.update(selected=cfg["selected"],params=cfg["params"],chosen_trial=chosen,calibration_sha256=hashfile(CAL))
    immutable(SEL,selection)
    return selection


def verify(guard,sel):
    if REPORT.exists():
        committed=read(REPORT)
        assert committed["selection_sha256"]==hashfile(SEL)
        return committed
    result=dict(selected=sel["selected"],status="FAIL",phase_b_released=False,gate={},heldout_episodes=0,
                selection_sha256=hashfile(SEL),sealed_hits=guard.sealed_hits)
    if sel["selected"]:
        cfg=read(CAL)
        name=cfg["selected"]
        assert hashfile(CAL)==sel["calibration_sha256"] and hashfile(V3/"phase2b_baselines/bridge_pca.npz")==cfg["bridge_sha256"]
        for file,h in sel["source_sha256"].items():
            assert hashfile(Path(__file__).with_name(file))==h
        manifest=read(PHASE/"splits_v2.json")
        roster=manifest["old_test_heldout"]
        ids={eid for fold in cfg["folds"] for eid in fold}
        train={r["instance_id"] for r in manifest["dev_cal"] if r["id"] in ids}
        assert len(roster)==len({r["id"] for r in roster})==155 and train.isdisjoint(r["instance_id"] for r in roster)
        probe=Readouts(M0/"P-Linear.npz")
        bridge=pca.Bridge.load()
        cache=OUT/"runtime/v42_dev_replay"
        cache.mkdir(exist_ok=True)
        immutable(cache/"provenance.json",dict(selection=hashfile(SEL),probe=hashfile(M0/"P-Linear.npz"),roster=[r["id"] for r in roster]))
        rows=[]
        for i,r in enumerate(roster):
            guard.check(r)
            path=cache/f"{i:03d}.json"
            if not path.is_file():
                e=episode(r,"test_heldout",probe,guard)
                score=scores(e,pca.smooth(bridge.errors(e["z"])),cfg)
                write(path,dict(id=e["id"],t=e["t"].tolist(),steps=e["steps"],success=e["success"],clean=e["clean"],scores=score.tolist()))
            rec=read(path)
            assert rec["id"]==r["id"]
            rows.append(dict(rec,t=np.asarray(rec["t"]),scores={name:np.asarray(rec["scores"])}))
        summary=measure(rows,cfg,methods=(name,))
        assert summary["n"]==155 and summary["t_cut"]==248.5
        gate={}
        for span,key,op,limit in LIMITS:
            value=summary["methods"][name][span][key]
            gate[span+"."+key]=dict(value=value,op=op,limit=limit,passed=bool(value is not None and (value>=limit if op==">=" else value<=limit)))
        first=synthetic(cfg)
        gate["synthetic_first"]=dict(value=first,op="<=",limit=85,passed=first is not None and first<=85)
        passed=all(v["passed"] for v in gate.values())
        result.update(status="PASS" if passed else "FAIL",phase_b_released=passed,gate=gate,old_test_heldout=summary,
                      heldout_episodes=len(rows),calibration_sha256=hashfile(CAL),sealed_hits=guard.sealed_hits)
    assert guard.sealed_hits==0
    immutable(REPORT,result)
    return result


def main():
    guard=configure()
    with (OUT/"runtime/v42_cpu.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        sel=freeze(guard)
        result=verify(guard,sel)
        lines=["# GuardAdapt v4.2 · NG-EGuard CPU 门控","",f"**{result['status']}**。69 局健康轨迹用于五折校准。此前的 Dev 结果参与了方法设计。",
               "", "| ρ | λ | 起报步 | OOS 总体误报/69 | 早警 Clean 误报/19 | 合成首报步 | 可行 |",
               "|---:|---:|---:|---:|---:|---:|---|"]
        for tr in sel["trials"]:
            p=tr["params"]
            lines.append(f"| {p['rho']} | {p['lam']} | {p['t0']} | {tr['alarms']} | {tr['early_clean_alarms']} | {tr['synthetic_first']} | {tr['eligible']} |")
        lines+=["",f"锁定方法 {sel['selected']}，本轮核验 {result['heldout_episodes']} 局。","",
                "| 指标 | 实测 | 门槛 | 达标 |","|---|---:|---:|---|"]
        for key,v in result["gate"].items():
            lines.append(f"| {key} | {v['value']:.4f} | {v['op']} {v['limit']} | {v['passed']} |")
        lines+=["","截窗为 t < 248.5，失败首报中位数只计实际检出的失败局。",f"生产 SealV3 命中 {guard.sealed_hits}。"]
        write(MD,"\n".join(lines)+"\n")
        if REPORT.exists():
            cache=OUT/"runtime/v42_dev_replay"
            if cache.exists():
                for p in cache.glob("*.json"):
                    p.unlink()
                cache.rmdir()
        print(result["status"],sel["selected"],result["gate"],flush=True)


if __name__=="__main__":
    main()
