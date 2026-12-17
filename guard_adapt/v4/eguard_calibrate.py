"""Five interleaved healthy Dev folds, with the 155 validation trajectories inaccessible here."""
from itertools import combinations, product
import hashlib
import fcntl
from pathlib import Path

import numpy as np

from guard_adapt.v3.baselines import timelydagger_pca as pca
from guard_adapt.v3.monitor_v3 import threshold
from p2c.common.probes import Readouts

from .b0_cpu import M0, PHASE, episode
from .eguard import NAMES, dd_channel, early_channels
from .monitor import ALPHA, cdf
from .runtime import OUT, V3, configure, read, write
from .stream import immutable


def load_dev(guard):
    ids = read(PHASE / "healthy_slope_stats.json")["episode_ids"]
    assert len(ids) == len(set(ids)) == 69
    roster = {r["id"]: r for r in read(PHASE / "splits_v2.json")["dev_cal"]}
    probe = Readouts(M0 / "P-Linear.npz")
    episodes = [episode(roster[eid], "dev_cal", probe, guard) for eid in sorted(ids)]
    assert all(e["success"] for e in episodes)
    return episodes


def fold_errors(eps, excluded):
    train = [(None, ep["z"]) for i, ep in enumerate(eps) if i % 5 not in excluded]
    mu, basis, _ = pca.fit_pca(train)
    return {i: pca.smooth(pca.errors_by_k(ep["z"], mu, basis, [226])[226])
            for i, ep in enumerate(eps) if i % 5 in excluded}


def oos_residuals(eps):
    # The final fit and each validation partition use the original B0 OOS split.
    full = {}
    for f in range(5):
        full.update(fold_errors(eps, (f,)))
    # For calibrating a CV fold, cross-fit its training errors with the outer
    # validation fold excluded everywhere, including the PCA feature estimator.
    inner = [{} for _ in range(5)]
    for a, b in combinations(range(5), 2):
        errors = fold_errors(eps, (a, b))
        for i, values in errors.items():
            outer = b if i % 5 == a else a
            inner[outer][i] = values
    return full, inner


def params_grid():
    for rho, t0, cap, lam in product((.20, .25), (50, 60), (200, 520), (.5, 1.)):
        yield {"rho": rho, "t0": t0, "cap": cap, "lam": lam}


def progress_curve(train, rho):
    longest = max(len(ep["t"]) for ep in train)
    return [float(np.quantile([ep["features"][i, 0] for ep in train if len(ep["t"]) > i], rho))
            for i in range(longest)]


def prepare(eps, train, errors):
    data = [eps[i] for i in train]
    cfg = {k: sorted(float(e["features"][:, col].max()) for e in data)
           for col, k in ((1, "dd"), (2, "ratio"))}
    raw_dd = [dd_channel(ep["features"], cfg) for ep in eps]
    cfg["dd_peaks"] = sorted(float(raw_dd[i].max()) for i in train)
    cfg["error"] = np.sort(np.concatenate([errors[i] for i in train])).tolist()
    dd_ranks = [cdf(raw, cfg["dd_peaks"]) for raw in raw_dd]
    error_ranks = [cdf(errors[i], cfg["error"]) for i in range(len(eps))]
    ref = sorted(float(dd_ranks[i].max()) for i in train)
    cfg["dd_only"] = {"reference": ref, "tau": threshold(ref, ALPHA)}
    curves = {rho: progress_curve(data, rho) for rho in (.20, .25)}
    return cfg, dd_ranks, error_ranks, curves


def fit_curves(eps, train, prepared, params):
    base, dd, error_rank, curves = prepared
    cfg = dict(base, progress_q=curves[params["rho"]], params=params)
    early = [early_channels(e["t"], e["features"][:, 0], rank, cfg["progress_q"], params)
             for e, rank in zip(eps, error_rank, strict=True)]
    for k, name in enumerate(NAMES):
        peaks = sorted(float(early[i][k].max()) for i in train)
        joint = sorted(max(float(dd[i].max()), float(cdf(early[i][k].max(), peaks))) for i in train)
        cfg[name] = {"early_peaks": peaks, "reference": joint, "tau": threshold(joint, ALPHA)}
    return cfg, early


def synthetic(cfg):
    # The stalled public trace starts at 25 so its prefix is fully specified.
    # Its late channels have zero drawdown and zero coupled-stall ratio.
    t = np.arange(0, 151, 5)
    early = early_channels(t, np.full(len(t), .05), np.full(len(t), .85), cfg["progress_q"], cfg["params"])
    dd = cdf(max(cdf(0., cfg["dd"]), cdf(0., cfg["ratio"])), cfg["dd_peaks"])
    return {name: np.maximum(dd, cdf(v[t >= 50], cfg[name]["early_peaks"]))
            for name, v in zip(NAMES, early, strict=True)}


def trial_key(name, p):
    return name, p["rho"], p["lam"], p["t0"], p["cap"]


def evaluate_folds(eps, full_errors, inner):
    trials = {}
    for fold in range(5):
        val = list(range(fold, len(eps), 5))
        train = sorted(inner[fold])
        assert set(train).isdisjoint(val) and len(train) + len(val) == len(eps)
        prepared = prepare(eps, train, inner[fold] | {i: full_errors[i] for i in val})
        dd = prepared[1]
        for params in params_grid():
            cfg, early = fit_curves(eps, train, prepared, params)
            synth = synthetic(cfg)
            for k, name in enumerate(NAMES):
                if name == "E1" and params["lam"] != .5:
                    continue
                cal = cfg[name]
                early_peak_ranks = {i: float(cdf(early[i][k].max(), cal["early_peaks"])) for i in val}
                flags = {i: max(float(dd[i].max()), early_peak_ranks[i]) > cal["tau"] for i in val}
                early_clean_ids = [eps[i]["id"] for i in val
                                   if eps[i]["clean"] and early_peak_ranks[i] > cal["tau"]]
                stats = dict(fold=fold, healthy=len(val), false_alarms=sum(flags.values()),
                             clean=sum(eps[i]["clean"] for i in val),
                             clean_false_alarms=sum(flags[i] for i in val if eps[i]["clean"]),
                             early_clean_false_alarms=len(early_clean_ids), early_clean_alarm_ids=early_clean_ids,
                             alarm_ids=[eps[i]["id"] for i in val if flags[i]], tau=cal["tau"],
                             synthetic_trigger_ticks=int((synth[name] > cal["tau"]).sum()),
                             synthetic_mean_risk=float(synth[name].mean()))
                key = trial_key(name, params)
                trials.setdefault(key, dict(name=name, params=params, folds=[]))["folds"].append(stats)
    for trial in trials.values():
        folds = trial["folds"]
        trial["healthy"] = sum(s["healthy"] for s in folds)
        trial["clean"] = sum(s["clean"] for s in folds)
        trial["false_alarms"] = sum(s["false_alarms"] for s in folds)
        trial["clean_false_alarms"] = sum(s["clean_false_alarms"] for s in folds)
        trial["h_fpr"] = trial["false_alarms"] / trial["healthy"]
        trial["clean_h_fpr"] = trial["clean_false_alarms"] / trial["clean"]
        trial["early_clean_false_alarms"] = sum(s["early_clean_false_alarms"] for s in folds)
        trial["early_clean_h_fpr"] = trial["early_clean_false_alarms"] / trial["clean"]
        assert trial["healthy"] == 69 and trial["clean"] == 19
        trial["eligible"] = (trial["h_fpr"] <= .16 and trial["early_clean_false_alarms"] == 0
                             and trial["clean_h_fpr"] <= .15)
        trial["synthetic_trigger_ticks"] = sum(s["synthetic_trigger_ticks"] for s in folds)
        trial["synthetic_mean_risk"] = sum(s["synthetic_mean_risk"] for s in folds) / len(folds)
    assert len(trials) == 40
    return list(trials.values())


def selection_key(trial):
    p = trial["params"]
    return (-trial["synthetic_trigger_ticks"], -trial["synthetic_mean_risk"], trial["name"] != "E2",
            p["t0"] != 50, p["cap"] != 520, trial["name"], p["rho"], p["lam"])


def confirm_prior_trials(trials, old):
    # Only eligibility is revised. The frozen folds, peaks/threshold decisions
    # and the input to every synthetic sensitivity tiebreak must reproduce.
    assert len(trials) == len(old["trials"]) == 40
    for new, prior in zip(trials, old["trials"], strict=True):
        for key, val in prior.items():
            if key not in ("folds", "eligible"):
                assert new[key] == val, (prior["name"], prior["params"], key)
        for row, previous in zip(new["folds"], prior["folds"], strict=True):
            assert all(row[k] == v for k, v in previous.items())


ARCHIVE_E3 = {
    "b0_eguard_selection.json": ("b0_eguard_selection_e3_v1.json", "3072131e225be258953b44fe8973d55ea2a99a09395caae3b78031d36bb84909"),
    "b0_eguard_calibration.json": ("b0_eguard_calibration_e3_v1.json", "98ec7b29bd6a2cfd036ad42f16a78b65007fa11cef078f9a95f1e6169db77333"),
    "b0_eguard_cpu.json": ("b0_eguard_cpu_e3_v1.json", "4621e52966f0aefa317732733ddc4d3529191c3528e87cd5bc3320d3d8af3284"),
    "B0_EGUARD_CPU.md": ("B0_EGUARD_CPU_E3_V1.md", "29860a05aba447a49028c3d2544fe2680e8265d2d44bdc40ac244eca98088393"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate_revision(guard):
    for original, (archive, expected) in ARCHIVE_E3.items():
        target = OUT / archive
        if not target.exists():
            source = OUT / original
            assert digest(source) == expected, original
            write(target, source.read_text())
        assert digest(target) == expected, archive
    sel_path, cal_path = OUT / "b0_eguard_selection.json", OUT / "b0_eguard_calibration.json"
    prior = read(OUT / ARCHIVE_E3[sel_path.name][0])
    cfg = read(OUT / ARCHIVE_E3[cal_path.name][0])
    params = dict(rho=.2, lam=1., t0=50, cap=520)
    assert prior["selected"] == cfg["selected"] == "E3" and prior["params"] == cfg["params"] == params
    assert len(cfg["E2"]["reference"]) == 69 and cfg["E2"]["tau"] == threshold(cfg["E2"]["reference"], ALPHA)
    trials = [r for r in prior["trials"] if r["name"] in ("E1","E2")]
    chosen, = [r for r in trials if r["name"] == "E2" and r["params"] == params]
    assert chosen["eligible"] and chosen["early_clean_false_alarms"] == 0 and chosen["clean_h_fpr"] <= .15 and chosen["h_fpr"] <= .16
    cfg["selected"] = "E2"
    if read(cal_path) != cfg:
        assert digest(cal_path) == ARCHIVE_E3[cal_path.name][1]
        write(cal_path, cfg)
    audit = {name: sha for name, sha in ARCHIVE_E3.values()}
    sel = dict(prior, selected="E2", params=params, trials=trials,
               eligible_candidates=sum(r["eligible"] for r in trials),
               verification_episodes_used=155, calibration_episodes=69,
               selection_revision="direct_E2_after_development_comparison",
               criterion="User-fixed rolling E2, after the E3 gate and inspection of all candidates on the same 155 Dev episodes.",
               calibration_sha256=digest(cal_path), archived_e3=audit,
               source_sha256={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_name("eguard.py"))})
    if read(sel_path) != sel:
        assert digest(sel_path) == ARCHIVE_E3[sel_path.name][1]
        write(sel_path, sel)
    assert guard.sealed_hits == 0
    print("Frozen E2", params, "reference", len(cfg["E2"]["reference"]), flush=True)


def main():
    guard = configure()
    with (OUT / "runtime/eguard_calibration.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        calibrate_revision(guard)


if __name__ == "__main__":
    main()
