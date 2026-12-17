"""Read-only attribution of the two common OOS Clean alarms in zero-based fold 3."""
from collections import Counter
import hashlib
import json

from .eguard_calibrate import fit_curves, fold_errors, load_dev, params_grid, prepare
from .eguard import NAMES
from .monitor import cdf
from .runtime import OUT, configure, read


def first_tick(ticks, ranks, tau):
    fired = ticks[ranks > tau]
    return int(fired[0]) if len(fired) else None


def fold_attribution():
    guard = configure()
    path = OUT / "b0_eguard_selection_infeasible_v0.json"
    if not path.exists():
        path = OUT / "b0_eguard_selection.json"
    selection = read(path)
    assert selection["status"] == "no_feasible_candidate"
    eps = load_dev(guard)
    fold = 3
    val = list(range(fold, len(eps), 5))
    train = [i for i in range(len(eps)) if i % 5 != fold]
    assert [eps[i]["id"] for i in val] == selection["folds"][fold]
    err = fold_errors(eps, (fold,))
    for other in range(5):
        if other != fold:
            nested = fold_errors(eps, (fold, other))
            err.update({i: e for i, e in nested.items() if i % 5 == other})
    prepared = prepare(eps, train, err)
    samples = {}
    limits = set()
    configs = 0
    for params in params_grid():
        cfg, early = fit_curves(eps, train, prepared, params)
        for k, name in enumerate(NAMES):
            if name == "E1" and params["lam"] != .5:
                continue
            trial = next(t for t in selection["trials"] if t["params"] == params and t["name"] == name)
            receipt = trial["folds"][fold]
            tau = cfg[name]["tau"]
            assert tau == receipt["tau"]
            limits.add(tau)
            alarm_ids = []
            for i in val:
                ep = eps[i]
                dd_ranks = prepared[1][i]
                early_ranks = cdf(early[i][k], cfg[name]["early_peaks"])
                dd_at = first_tick(ep["t"], dd_ranks, tau)
                early_at = first_tick(ep["t"], early_ranks, tau)
                if dd_at is None and early_at is None:
                    continue
                alarm_ids.append(ep["id"])
                if ep["clean"]:
                    sample = samples.setdefault(ep["id"], dict(terminal_steps=ep["steps"], results=Counter()))
                    sample["results"][(dd_at, early_at, float(dd_ranks.max()))] += 1
            assert alarm_ids == receipt["alarm_ids"]
            configs += 1
    assert guard.sealed_hits == 0 and configs == len(selection["trials"])
    rows = []
    for eid, sample in samples.items():
        rows.append(dict(id=eid, terminal_steps=sample["terminal_steps"],
                         outcomes=[dict(dd_first=dd, early_first=early, dd_peak=peak, config_count=n)
                                   for (dd, early, peak), n in sample["results"].items()]))
    return dict(fold=fold, train=len(train), validation=len(val), configs=configs,
                joint_thresholds=sorted(limits), healthy_clean_alarms=rows,
                selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), sealed_hits=guard.sealed_hits)


if __name__ == "__main__":
    print(json.dumps(fold_attribution(), indent=2))
