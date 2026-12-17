"""CPU-only freeze, archive integrity verification and six paired monitor replays."""
import hashlib
from statistics import median
from functools import lru_cache
import numpy as np

from .runtime import ROOT, OUT, V3, configure, progress, read, write
from .monitor import PublicChannels, MODELS, fit, scores
from guard_adapt.v3.baselines import timelydagger_pca as pca
from p2c.common.probes import Readouts

M0 = ROOT/"outputs/libero_m0_m1_probe/m0"
PHASE = ROOT/"outputs/p2c_gate_a/phase0"
HIST = V3/"overnight_p1_p2a"


def features(t,p,state,window=25):
    monitor = PublicChannels(window)
    return np.asarray([monitor.step(int(i),float(v),s) for i,v,s in zip(t,p,state,strict=True)])


@lru_cache(maxsize=1)
def authorized_episodes():
    manifest=read(PHASE/"splits_v2.json")
    ids=set(read(PHASE/"healthy_slope_stats.json")["episode_ids"])
    by_key={("dev_cal",r["id"]):r for r in manifest["dev_cal"] if r["id"] in ids}
    by_key.update({("test_heldout",r["id"]):r for r in manifest["old_test_heldout"]})
    assert len(ids)==69 and len(by_key)==224
    return by_key

def episode(row, split, probe, guard):
    if authorized_episodes().get((split,row["id"]))!=row:
        raise PermissionError("Episode is outside the frozen B0 replay rosters")
    guard.check(row)
    eid = row["id"]
    assert eid.startswith("m0-") and "/" not in eid
    folder = M0/"data"/split/eid
    meta = read(folder/"episode.json")
    audit = read(M0/"audit"/split/(eid+".json"))
    assert all(meta[k]==row[k] for k in ("id","variant_id","init_index","seed","policy_seed"))
    assert audit["id"]==eid and type(audit["success"]) is bool
    with np.load(folder/"public.npz",allow_pickle=False) as data:
        keep = data["t"] < audit["terminal_step"]
        t,z,x = (data[k][keep] for k in ("t","z_minus4_mean","proprio"))
    p = probe.score(dict(z_minus4_mean=z))["p_lin_clamped"]
    return dict(id=eid,t=t,z=z.astype(np.float64),features=features(t,p,x),
                steps=audit["terminal_step"],success=audit["success"],clean=row["perturbation_type"]=="clean")


def calibrate(rows, probe, guard):
    eps = [episode(r,"dev_cal",probe,guard) for r in rows]
    assert len(eps)==69 and all(e["success"] for e in eps)
    folds = []
    for i in range(5):
        test = eps[i::5]
        ids = {e["id"] for e in test}
        train = [(None,e["z"]) for e in eps if e["id"] not in ids]
        mean, basis, _ = pca.fit_pca(train)
        for ep in test:
            error = pca.errors_by_k(ep["z"],mean,basis,[226])[226]
            ep["error"] = pca.smooth(error)
        folds.append(sorted(ids))
        progress("pca_fold",fold=i+1,train=len(train),oos=len(test))
    cfg = fit(eps)
    tables = [scores(e["t"],e["features"],e["error"],cfg) for e in eps]
    cfg["health_selection"]={}
    for name in MODELS:
        flags=[bool(np.any(tab[name]>cfg[name]["tau"])) for tab in tables]
        rates=[sum(flags[i::5])/len(flags[i::5]) for i in range(5)]
        early=sum(bool(np.any(tab[name][ep["t"]<=150]>cfg[name]["tau"])) for ep,tab in zip(eps,tables))
        cfg["health_selection"][name]=[max(rates),sum(flags),early]
    cfg.update(folds=folds,rank=226,window=25,flat_window=30,smoothing=3,
               inner_cdf="pooled healthy public samples, OOS PCA",outer_cdf="69 episode maxima",
               bridge_sha256=hashlib.sha256((V3/"phase2b_baselines/bridge_pca.npz").read_bytes()).hexdigest())
    write(OUT/"b0_calibration.json",cfg)
    return cfg


def replay(ep, bridge, cfg):
    err = pca.smooth(bridge.errors(ep["z"]))
    return {k:ep[k] for k in ("steps","t","success","clean")} | {"scores":scores(ep["t"],ep["features"],err,cfg)}


def measure(rows, cfg, methods=(*MODELS,"dd_ratio60","Bridge-PCA","Elapsed")):
    if not rows:
        return None
    cut = median([r["steps"] for r in rows if r["success"]]) if any(r["success"] for r in rows) else None
    answer = {}
    for name in methods:
        out = {}
        for stage in ("full","cut"):
            if stage=="cut" and cut is None:
                out[stage] = None
                continue
            pos, neg, times = [], [], []
            clean = []
            for r in rows:
                t = r["t"]
                keep = t<cut if stage=="cut" else np.ones(len(t),dtype=bool)
                t,score = t[keep],r["scores"][name][keep]
                alarm = t[score>cfg[name]["tau"]]
                if r["success"]:
                    neg.append(float(score.max()))
                    if r["clean"]:
                        clean.append(bool(len(alarm)))
                else:
                    pos.append(float(score.max()))
                    if len(alarm):
                        times.append(int(alarm[0]))
            good = np.sort(neg)
            auc = (np.searchsorted(good,pos,"left")+np.searchsorted(good,pos,"right")).mean()/(2*len(neg)) if pos and neg else None
            out[stage] = dict(auroc=auc,recall=len(times)/len(pos) if pos else None,
                              h_fpr=sum(v>cfg[name]["tau"] for v in neg)/len(neg) if neg else None,
                              clean_h_fpr=sum(clean)/len(clean) if clean else None,
                              failures=len(pos),healthy=len(neg),clean_healthy=len(clean),detected=len(times),
                              median_t_star=median(times) if times else None)
        answer[name]=out
    return dict(n=len(rows),t_cut=cut,methods=answer)


def archive(guard,bridge,cfg):
    index = read(HIST/"part2_supplement_new_traces.json")
    plan_file = ROOT/"outputs/guard_adapt_diag_e/schedules_e.json"
    assert hashlib.sha256(plan_file.read_bytes()).hexdigest()==index["sha256"]["schedule"]
    plans = read(plan_file)
    by_cell, pooled, missing = {}, [], {}
    for name, record in index["cells"].items():
        folder = (HIST/name).resolve()
        assert folder.is_relative_to(HIST/"cells") and folder==__import__("pathlib").Path(record["source"])
        roster = plans[record["group"]][record["cohort"]]
        for r in roster:
            guard.check(r)
            guard.assert_open("libero_10/"+r["task"],r["init_index"])
        digest = hashlib.sha256()
        subset = []
        for i,r in enumerate(roster):
            payload = (folder/f"episode-{i:03d}.json").read_bytes()
            digest.update(hashlib.sha256(payload).digest())
            ep = __import__("json").loads(payload)
            assert ep["instance"]==r and ep["sealed_hits"]==0
            tr = ep["monitor_trace"]
            if "z_minus4_mean" not in tr:
                continue
            t = np.asarray(tr["t"])
            subset.append(replay(dict(t=t,z=tr["z_minus4_mean"],features=features(t,tr["p"],tr["proprio"]),
                                      steps=ep["steps"],success=ep["success"],clean=record["cohort"]=="clean"),bridge,cfg))
        assert digest.hexdigest()==record["episodes_sha256"] and len(roster)==20
        by_cell[name]=measure(subset,cfg)
        if len(subset)<len(roster):
            missing[name]=len(roster)-len(subset)
        pooled.extend(subset)
    return dict(cells=by_cell,missing_features=missing,pooled=measure(pooled,cfg))


def top(result):
    def key(name):
        full, cut = (result["methods"][name][s] for s in ("full","cut"))
        r,fpr,clean,auc,t = cut["recall"],full["h_fpr"],full["clean_h_fpr"],full["auroc"],full["median_t_star"]
        eligible = r>=.60 and t is not None and t<=150 and fpr<=.12 and clean is not None and clean<=.12 and auc>=.90
        return (eligible,r,-fpr,auc,-(t if t is not None else 10000))
    rank = sorted(MODELS,key=key,reverse=True)
    return [m for m in rank if key(m)==key(rank[0])][:2]


def main():
    guard = configure()
    manifest = read(PHASE/"splits_v2.json")
    ids = set(read(PHASE/"healthy_slope_stats.json")["episode_ids"])
    rows = sorted((r for r in manifest["dev_cal"] if r["id"] in ids), key=lambda r:r["id"])
    held = manifest["old_test_heldout"]
    assert len(held)==155 and {r["instance_id"] for r in rows}.isdisjoint(r["instance_id"] for r in held)
    probe = Readouts(M0/"P-Linear.npz")
    bridge = pca.Bridge.load()
    cfg = calibrate(rows,probe,guard)
    history = archive(guard,bridge,cfg)
    if history["pooled"]:
        chosen,source = top(history["pooled"]), "archived development cohorts"
    else:
        stats=cfg["health_selection"]
        best=min(stats.values())
        chosen,source=[m for m in MODELS if stats[m]==best][:2], "69 healthy OOS episodes only: minimum worst-fold H-FPR, false alarms, then early false alarms; candidate order breaks three-way ties"
    write(OUT/"b0_selection.json",dict(shortlist=chosen,source=source,grid_scans=0))
    old = measure([replay(episode(r,"test_heldout",probe,guard),bridge,cfg) for r in held],cfg)
    write(OUT/"b0_cpu.json",dict(old_test_heldout=old,history=history,shortlist=chosen,sealed_hits=guard.sealed_hits))
    progress("b0_cpu_complete",shortlist=chosen)

if __name__ == "__main__":
    main()
