"""Gate 0A risk at the public five-step replan cadence, plus online ACI."""
from __future__ import annotations

import math
import numpy as np

from p2c.common.monitor import Statistics


def conformal_threshold(maxima, alpha):
    if alpha <= 0:
        return math.inf
    if alpha >= 1:
        return -math.inf
    if not len(maxima):
        raise ValueError("Empty conformal calibration cohort")
    rank = math.ceil((len(maxima) + 1) * (1.0 - alpha))
    return math.inf if rank > len(maxima) else float(np.sort(maxima)[rank - 1])


class AdaptiveThreshold:
    """Update from each verified healthy outcome; the threshold is fixed within an episode."""
    def __init__(self, frozen, gamma):
        if frozen["rule"] != "joint" or not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("ACI requires a joint risk score and positive gamma")
        self.maxima = frozen["risk_reference"]
        self.target = self.alpha = frozen["alpha"]
        self.gamma = gamma

    def threshold(self):
        return conformal_threshold(self.maxima, self.alpha)

    def observe_healthy(self, peak):
        if not np.isfinite(peak):
            raise ValueError("Non-finite episode risk")
        missed_coverage = int(peak > self.threshold())
        self.alpha += self.gamma * (self.target - missed_coverage)
        return missed_coverage


def components(t, p, proprio, settings):
    t, p = np.asarray(t), np.asarray(p, dtype=np.float64)
    state = np.asarray(proprio, dtype=np.float64)
    if t.ndim != 1 or p.shape != t.shape or state.shape != (len(t), 8):
        raise ValueError("Expected [T] time, [T] progress and [T,8] public proprio")
    if not len(t) or not np.array_equal(t, 5 * np.arange(len(t))) or not np.isfinite(state).all():
        raise ValueError("Expected contiguous five-step samples starting at reset")
    stats = Statistics()
    ema, drawdown, pure_stall = np.empty(len(t)), np.empty(len(t)), np.empty(len(t))
    for i, (step, score) in enumerate(zip(t, p)):
        drawdown[i], pure_stall[i], _, _ = stats.update(int(step), float(score))
        ema[i] = stats.ema
    if settings["kind"] == "baseline":
        return drawdown, pure_stall

    lag = settings["window"] // 5
    pos = state[:, :3]
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=1))]
    displacement = np.linalg.norm(pos[lag:] - pos[:-lag], axis=1)
    ratio = (lengths[lag:] - lengths[:-lag]) / (displacement + .01)
    stuck = np.zeros(len(t), dtype=bool)
    stuck[lag:] = ((ema[lag:] - ema[:-lag] <= .02)
                   & ((displacement < settings["d_min"]) | (ratio > settings["rho"])))
    k = np.zeros(len(t))
    if settings["kind"] == "consecutive":
        for i in range(1, len(t)):
            k[i] = k[i - 1] + 5 if stuck[i] else 0.
    elif settings["kind"] == "ratio60":
        # At t>=60, the twelve intervals ending at (t-55), ..., t cover (t-60,t].
        hits = np.cumsum(stuck, dtype=np.int64)
        k[12:] = (hits[12:] - hits[:-12]) / 12.
    else:
        raise ValueError(settings["kind"])
    return drawdown, k


def joint_risk(d, k, frozen):
    def cdf(samples, reference):
        return np.searchsorted(reference, samples, side="right") / len(reference)
    return np.maximum(cdf(d, frozen["d_reference"]), cdf(k, frozen["k_reference"]))


def freeze(settings, maxima, alpha, rule):
    if np.asarray(maxima).ndim != 2 or np.asarray(maxima).shape[1] != 2:
        raise ValueError("Expected healthy per-episode maxima [n,2]")
    d, k = np.asarray(maxima, dtype=np.float64).T
    frozen = dict(settings, rule=rule, alpha=alpha, d_reference=sorted(d.tolist()),
                  k_reference=sorted(k.tolist()))
    frozen["risk_reference"] = sorted(joint_risk(d, k, frozen).tolist())
    if rule == "joint":
        frozen["threshold"] = conformal_threshold(frozen["risk_reference"], alpha)
    elif rule == "bonferroni":
        frozen["tau_d"] = conformal_threshold(d, alpha / 2)
        frozen["tau_k"] = conformal_threshold(k, alpha / 2)
    else:
        raise ValueError(rule)
    return frozen


def apply_components(d, k, frozen):
    risk = joint_risk(d, k, frozen)
    if frozen["rule"] == "bonferroni":
        alarm = (d > frozen["tau_d"]) | (k > frozen["tau_k"])
    else:
        alarm = risk > frozen["threshold"]
    return {"risk": risk, "alarm": alarm, "peak_risk": float(np.max(risk))}


def score_trace(t, p, proprio, frozen):
    """Return aligned joint rank scores, static alarm flags and the episode peak."""
    return apply_components(*components(t, p, proprio, frozen), frozen)
