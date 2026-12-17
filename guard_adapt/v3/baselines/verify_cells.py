"""Recompute accepted paired holdout and rescue counts from the individual receipts."""
import math
from statistics import median
import numpy as np
from .phase2b_paths import OUT
from .timelydagger_pca import read
from guard_adapt.gate0a_v2 import risk, selected_config
from guard_adapt.pilot_data import ident, seed
from guard_adapt.v3.paired_eval import check


def scores(rows, threshold, cutoff=None):
    peaks=[]
    alarms=[]
    for success,steps,t,trace in rows:
        observed=[(i,v) for i,v in zip(t,trace,strict=True) if cutoff is None or i<cutoff]
        peaks.append(max(v for _,v in observed))
        alarms.append(next((t for t,v in observed if v>threshold),None))
    fail=[i for i,r in enumerate(rows) if not r[0]]
    ok=[i for i,r in enumerate(rows) if r[0]]
    auc=(sum(float(peaks[i]>peaks[j])+.5*float(peaks[i]==peaks[j]) for i in fail for j in ok)/(len(fail)*len(ok))
         if fail and ok else None)
    return auc,sum(alarms[i] is not None for i in fail),sum(alarms[i] is not None for i in ok)


def verify(cells,reference,folds):
    cfg=selected_config()
    nc=episodes=0
    for c in cells:
        if c["status"] not in ("PASS","STREAM_EXHAUSTED"):
            continue
        group,k,stream_seed=c["group"],c["k"],c["stream_seed"]
        d=OUT/"cells"/c["block"]/group/f"seed-{stream_seed}"
        spec=read(d/"protocol.json")
        fold=folds[group]
        order=list(range(len(fold["stream"])))
        if stream_seed:
            order=np.random.default_rng(seed("stream-order",group,stream_seed)).permutation(len(order)).tolist()
        assert spec["roster"]==[fold["stream"][i] for i in order]
        assert spec["init_seed"]==seed("diag-init","C",spec["update_seed_scope"])
        ledger=[read(d/f"stream-{i:03d}.json") for i in range(c["n_stream"])]
        assert all(r["instance"]==spec["roster"][i] and r["sealed_hits"]==0 for i,r in enumerate(ledger))
        actual=c.get("actual_k",k)
        if c["status"]=="STREAM_EXHAUSTED":
            assert 0<=actual<k and len(ledger)==len(spec["roster"])
        else:
            assert actual==k
        assert sum(r["effective_update"] for r in ledger)==actual and sum(r["human_steps"] for r in ledger)==c["human_steps"]
        for cohort in ("main","clean"):
            expected=fold[cohort]
            assert spec[cohort]==expected and len(expected)==20
            historical=reference[group,k][cohort]["episodes"]
            summary=c[cohort]
            rows=[]
            wins=losses=0
            for i,src in enumerate(expected):
                check(src)
                ep=read(d/f"k{k}"/cohort/f"episode-{i:03d}.json")
                assert ep["instance"]==src and ep["instance_id"]==ident(src) and ep["sealed_hits"]==0
                for r in (summary["episodes"][i],historical[i]):
                    assert (r["instance_id"],r["seed"])==(ident(src),src["seed"])
                y=ep["success"]
                assert type(y) is bool and y==summary["episodes"][i]["success"]
                wins+=y and not historical[i]["success"]
                losses+=historical[i]["success"] and not y
                tr=ep["monitor_trace"]
                assert tr["t"]==list(range(0,ep["steps"],5))
                if c["block"] in ("b1","b3"):
                    z=ep["external_gate"]["score"]
                    tau=c["gate_threshold"]
                else:
                    z=risk({n:np.asarray(tr[n]) for n in ("ema_dd","ratio60")},cfg)
                    tau=cfg["threshold"]
                rows.append((y,ep["steps"],tr["t"],z))
            assert sum(r[0] for r in rows)==summary["sr"]["numerator"] and summary["sr"]["denominator"]==20
            discordant=wins+losses
            p=min(1.,2*sum(math.comb(discordant,j) for j in range(min(wins,losses)+1))/2**discordant)
            paired=c["vs_arm_c"][cohort]
            assert (wins,losses,p)==(paired["wins"],paired["losses"],paired["mcnemar_exact_twosided_p"])
            times=[r[1] for r in rows if r[0]]
            cut=median(times) if times else None
            assert cut==summary["gate"]["t_cut"]
            windows=[("full",None)]+([("same_window",cut)] if cut else [])
            for name,t in windows:
                auc,detected,false=scores(rows,tau,t)
                s=summary["gate"][name]
                assert ((auc is None and s["auroc"] is None) or math.isclose(auc,s["auroc"],abs_tol=1e-12))
                assert detected==s["recall"]["count"] and false==s["h_fpr"]["count"]
            episodes+=len(rows)
        if c["human_steps"]:
            assert math.isclose(c["rohe_gain_per_human_step"],c["vs_base"]["main"]["delta_successes"]/c["human_steps"])
        else:
            assert c["rohe_gain_per_human_step"] is None
        nc+=1
    return dict(paired_cells=nc,episode_receipts=episodes,passed=True)
