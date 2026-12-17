"""Episode-calibrated Bridge-PCA on frozen public features; no sklearn dependency."""
from collections import deque
from io import BytesIO
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np

from .phase2b_paths import HISTORY, OUT, ROOT, atomic, isolate, write
from guard_adapt.v3.monitor_v3 import threshold, auroc, proportion


def read(path):
    return json.loads(path.read_bytes())


def calibrated_episodes(guard):
    phase = ROOT/"outputs/p2c_gate_a/phase0"
    ids = read(phase/"healthy_slope_stats.json")["episode_ids"]
    split = read(phase/"splits_v2.json")["dev_cal"]
    index = {row["id"]: row for row in split}
    assert len(ids) == len(set(ids)) == 69
    base = ROOT/"outputs/libero_m0_m1_probe/m0"
    for eid in sorted(ids):
        row = index[eid]
        guard.check(row)
        d = base/"data/dev_cal"/eid
        metadata = read(d/"episode.json")
        assert all(metadata[k] == row[k] for k in ("id", "variant_id", "init_index", "seed", "policy_seed"))
        audit = read(base/"audit/dev_cal"/(eid+".json"))
        assert audit["id"] == eid and audit["success"] is True
        with np.load(d/"public.npz", allow_pickle=False) as data:
            take = data["t"] < audit["terminal_step"]
            yield row, data["z_minus4_mean"][take].astype(np.float64)


def smooth(values, window=3):
    prefix = np.r_[0., np.cumsum(values)]
    end = np.arange(1, len(prefix))
    start = np.maximum(0, end-window)
    return (prefix[end]-prefix[start])/(end-start)


class Bridge:
    def __init__(self, mean, basis):
        self.mean = mean
        self.basis = basis
        self.history = deque(maxlen=3)

    def errors(self, features):
        centered = np.asarray(features, dtype=np.float64) - self.mean
        proj = centered @ self.basis.T
        return np.linalg.norm(centered-proj @ self.basis, axis=-1)

    def step(self, z):
        raw = float(self.errors(z))
        self.history.append(raw)
        return raw, sum(self.history)/len(self.history)

    @classmethod
    def load(cls):
        with np.load(OUT/"bridge_pca.npz", allow_pickle=False) as f:
            return cls(f["mean"], f["basis"])


class FeedbackThreshold:
    """A confirmed correction lowers the threshold; agreement raises it for the next episode."""
    def __init__(self, initial, beta=.01):
        self.value = initial
        self.beta = beta

    def observe(self, sign):
        if sign not in (-1, 0, 1):
            raise ValueError(sign)
        self.value *= math.exp(-self.beta*sign)


def operating_points(rows, field, tau):
    from statistics import median
    cutoff = [r["steps"] for r in rows if r["success"]]
    cutoff = median(cutoff) if cutoff else None
    def at(cut):
        positives, negatives, alarms = [], [], []
        false = 0
        for r in rows:
            scores = [(t,s) for t,s in zip(r["t"],r[field], strict=True) if cut is None or t < cut]
            first = next((t for t,s in scores if s > tau), None)
            peak = max(s for _,s in scores)
            if r["success"]:
                negatives.append(peak)
                false += first is not None
            else:
                positives.append(peak)
                if first is not None:
                    alarms.append(first)
        return dict(auroc=auroc(positives,negatives), recall=proportion(len(alarms),len(positives)),
                    h_fpr=proportion(false,len(negatives)), median_t_star=median(alarms) if alarms else None)
    return dict(full=at(None), t_cut=cutoff, same_window=at(cutoff) if cutoff else None)


def fit_pca(episodes):
    x = np.concatenate([z for _, z in episodes])
    assert x.ndim == 2 and np.isfinite(x).all()
    mean = x.mean(axis=0)
    _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt, np.cumsum(singular**2) / np.dot(singular, singular)


def errors_by_k(z, mean, basis, dimensions):
    centered = np.asarray(z, dtype=np.float64) - mean
    energy = np.sum(centered**2, axis=1)
    cumulative = np.cumsum((centered @ basis[:max(dimensions)].T)**2, axis=1)
    return {k: np.sqrt(np.maximum(0, energy - cumulative[:, k-1])) for k in dimensions}


def collect_peaks(episodes, mean, basis, peaks):
    for row, z in episodes:
        for k, raw in errors_by_k(z, mean, basis, peaks).items():
            eid = row["id"]
            assert eid not in peaks[k]
            peaks[k][eid] = dict(raw=float(raw.max()), smooth3=float(smooth(raw).max()))


def summarize_peaks(peaks, ids):
    assert set(peaks) == set(ids)
    out = {}
    for field in ("raw", "smooth3"):
        values = [peaks[eid][field] for eid in ids]
        reference = sorted(values)
        tau = threshold(reference, .15)
        out[field] = dict(reference=reference, peaks_in_id_order=values, threshold=tau,
                          healthy_fpr=proportion(sum(v > tau for v in values), len(ids)))
    return out


def run_cpu():
    guard = isolate()
    episodes = list(calibrated_episodes(guard))
    ids = [r["id"] for r, _ in episodes]
    assert ids == sorted(ids) and len(set(ids)) == 69
    mean, vt, explained = fit_pca(episodes)
    k = int(np.searchsorted(explained, .95) + 1)
    assert k == 226
    dimensions = sorted({8, 16, 32, 64, 128, k})
    insample = {dim: {} for dim in dimensions}
    oos = {dim: {} for dim in dimensions}
    collect_peaks(episodes, mean, vt, insample)
    folds = [ids[i::5] for i in range(5)]
    for holdout in folds:
        held = set(holdout)
        train = [(r,z) for r,z in episodes if r["id"] not in held]
        test = [(r,z) for r,z in episodes if r["id"] in held]
        assert len(train) + len(test) == 69 and len(test) == len(held)
        fold_mean, fold_basis, _ = fit_pca(train)
        collect_peaks(test, fold_mean, fold_basis, oos)
    scan = {dim: dict(in_sample=summarize_peaks(insample[dim], ids),
                      five_fold_oos=summarize_peaks(oos[dim], ids)) for dim in dimensions}
    calibration = scan[k]["five_fold_oos"]
    bridge = Bridge(mean, vt[:k])
    buf = BytesIO()
    np.savez(buf, mean=mean, basis=vt[:k])
    atomic(OUT/"bridge_pca.npz", buf.getvalue())
    results = dict(status="RUNNING", calibration=calibration, k=k, k95=k,
                   calibration_method="five_fold_oos", calibration_folds=folds,
                   calibration_scan=scan, explained_variance=float(explained[k-1]),
                   feature_dim=len(mean), points=sum(len(z) for _,z in episodes), alpha=.15, smoothing=3,
                   online_score="smooth3", fta_beta=.01, calibration_ids=ids, sealed_hits=guard.sealed_hits)
    archive=read(HISTORY/"part2_supplement_new_traces.json")
    cfg=read(ROOT/"outputs/guard_adapt_gate0/gate0a_v2_report.json")["frozen_monitor"]
    sched=ROOT/"outputs/guard_adapt_diag_e/schedules_e.json"
    assert hashlib.sha256(sched.read_bytes()).hexdigest()==archive["sha256"]["schedule"]
    plans=read(sched)
    cohorts={}
    for name, record in archive["cells"].items():
        folder=HISTORY/name
        assert folder.resolve()==Path(record["source"]).resolve() and folder.resolve().is_relative_to(HISTORY/"cells")
        roster=plans[record["group"]][record["cohort"]]
        for r in roster:
            guard.check(r)
            guard.assert_open("libero_10/"+r["task"],r["init_index"])
        digest=hashlib.sha256()
        available=0
        paired_rows=[]
        for i,r in enumerate(roster):
            data=(folder/f"episode-{i:03}.json").read_bytes()
            digest.update(hashlib.sha256(data).digest())
            ep=json.loads(data)
            assert ep["instance"]==r and ep["sealed_hits"]==0
            trace=ep["monitor_trace"]
            if "z_minus4_mean" in trace:
                raw=bridge.errors(trace["z_minus4_mean"])
                available+=1
                paired_rows.append(dict(t=trace["t"],steps=ep["steps"],success=ep["success"],
                                        raw=raw.tolist(),smooth3=smooth(raw).tolist()))
        assert digest.hexdigest()==record["episodes_sha256"] and len(roster)==20
        full=record["discrete_stride5"]
        cut=record["elapsed_time"]["windows"].get("t_cut")
        cohorts[name]=dict(n=len(roster), frozen_feature_episodes=available, source_sha256=digest.hexdigest(),
                           dd_ratio60=dict(full_auroc=full["auroc"], **full["modes"]["static"],
                                           t_cut=record["elapsed_time"]["t_cut"],
                                           t_cut_auroc=cut["metrics"]["auroc"] if cut else None),
                           bridge={key:operating_points(paired_rows,key,val["threshold"]) for key,val in calibration.items()}
                           if available==len(roster) else None)
    results.update(archived_holdouts=cohorts, frozen_feature_episodes=sum(c["frozen_feature_episodes"] for c in cohorts.values()),
                   archived_episodes=sum(c["n"] for c in cohorts.values()),sealed_hits=guard.sealed_hits)
    assert guard.sealed_hits==0
    write(OUT/"b1_timelydagger.json",results)
    atomic(OUT/"PROGRESS_B_SUMMARY.md",f"# Phase 2B\n\nB0 PASS。B1 已按 69 局拟合 PCA，k={k}。已核对 {len(cohorts)} 个历史队列。\n".encode())
    print("B1 CPU",k,results["frozen_feature_episodes"],results["archived_episodes"],flush=True)


if __name__ == "__main__":
    run_cpu()
