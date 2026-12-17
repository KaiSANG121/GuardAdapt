"""Dual conformal monitoring at the five-step replan cadence."""
from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np




@dataclass
class Statistics:
    t: int = -5
    ema: float = 0.
    peak: float = 0.
    progress: float = 0.
    t_progress: int = 0

    def update(self, t, score):
        if t != self.t + 5 or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Scores must be finite clamped values, every five steps from reset")
        self.ema = float(score) if t == 0 else 0.3 * float(score) + 0.7 * self.ema
        new_peak = t == 0 or self.ema > self.peak
        new_progress = t == 0 or self.ema > self.progress + 0.03
        if new_peak:
            self.peak = self.ema
        if new_progress:
            self.t_progress, self.progress = t, self.ema
        self.t = t
        return self.peak - self.ema, t - self.t_progress, new_peak, new_progress


def trigger_type(drawdown, stall, tau_D, tau_S):
    d, s = drawdown > tau_D, stall > tau_S
    if d and s:
        return "both"
    if d:
        return "drawdown"
    if s:
        return "stall"
    return None


class Monitor:
    def __init__(self, tau_D, tau_S):
        self.tau_D, self.tau_S = float(tau_D), float(tau_S)
        self.stats = Statistics()
        self.anchors = {}
        self.pre_series = deque(maxlen=6)
        self.first_trigger = None

    def update(self, obs, t, scores):
        from .public_obs import assert_public_obs
        assert_public_obs(obs)
        values = {k: float(scores[k]) for k in ("p_lin_raw", "p_lin_clamped", "p_distill", "p_distill_logit")}
        if not all(map(isfinite, values.values())):
            raise ValueError("Non-finite progress")
        d, s, peak, progress = self.stats.update(t, values["p_lin_clamped"])
        self.pre_series.append((t, values))
        alarm = trigger_type(d, s, self.tau_D, self.tau_S)
        first = alarm is not None and self.first_trigger is None
        if peak or progress or first:
            packet = {"t":t, "ema":self.stats.ema, "scores":values,
                      "obs":{k:v.copy() if isinstance(v, np.ndarray) else v for k,v in obs.items()}}
            if t == 0:
                self.anchors["A_0"] = packet
            if peak:
                self.anchors["A_peak"] = packet
            if progress:
                self.anchors["A_onset"] = packet
            if first:
                self.first_trigger = (t, alarm)
                self.anchors["A_tstar"] = packet
        return alarm


def window_slopes(t, y, W, lag):
    """Exact Theil–Sen slopes per window anchored at t[i], using [t[i]+lag, t[i]+W]."""
    t, y = np.asarray(t), np.asarray(y, dtype=np.float64)
    if len(t) != len(y) or np.any(np.diff(t) != 5) or lag < 0 or W % 5 or lag % 5 or W - lag < 15:
        raise ValueError("Need a contiguous five-step series and at least four samples per window")
    if len(t) <= W // 5:
        return np.empty(0)
    windows = np.lib.stride_tricks.sliding_window_view(y, W // 5 + 1)[:, lag // 5:]
    i, j = np.triu_indices(windows.shape[1], 1)
    return np.median((windows[:,j] - windows[:,i]) / (5 * (j - i)), axis=1)

