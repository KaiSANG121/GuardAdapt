"""Causal E-Guard scores shared by calibration, replay and online deployment."""
from collections import deque

import numpy as np

from guard_adapt.v3.monitor_v3 import midcdf as scalar_cdf
from .monitor import cdf

NAMES = ("E1", "E2", "E3")


class Deficits:
    def __init__(self):
        self.raw = deque(maxlen=6)
        self.weighted = deque(maxlen=6)
        self.count = 0
        self.total = 0.

    def update(self, t, ema, error_rank, curve, params):
        if t < 25:
            return (0., 0., 0.)
        index = min(t, params["cap"]) // 5
        q = curve[min(index, len(curve) - 1)]
        deficit = max(0., q - ema)
        weighted = (1. + params["lam"] * max(0., error_rank - .5)) * deficit
        self.raw.append(deficit)
        self.weighted.append(weighted)
        self.count += 1
        self.total += weighted
        if t < params["t0"]:
            return (0., 0., 0.)
        return (sum(self.raw) / len(self.raw), sum(self.weighted) / len(self.weighted),
                self.total / self.count)


def early_channels(t, ema, error_rank, curve, params):
    if not np.array_equal(t, np.arange(len(t)) * 5):
        raise ValueError("E-Guard requires consecutive replanning ticks from time zero")
    history = Deficits()
    return np.array([history.update(int(tick), float(p), float(rank), curve, params)
                     for tick, p, rank in zip(t, ema, error_rank, strict=True)]).T


def dd_channel(features, cfg):
    return np.maximum(cdf(features[:, 1], cfg["dd"]), cdf(features[:, 2], cfg["ratio"]))


def scores(t, features, error, cfg):
    ranks = cdf(error, cfg["error"])
    early = early_channels(t, features[:, 0], ranks, cfg["progress_q"], cfg["params"])
    dd = cdf(dd_channel(features, cfg), cfg["dd_peaks"])
    return {name: np.maximum(dd, cdf(values, cfg[name]["early_peaks"]))
            for name, values in zip(NAMES, early, strict=True)}


class EGuard:
    """One independent state per episode. Inputs are the current public features."""
    def __init__(self, cfg, name):
        if name not in (*NAMES, "dd_only"):
            raise ValueError(f"Unknown E-Guard channel {name}")
        self.cfg = cfg
        self.name = name
        self.history = Deficits()
        self.next_tick = 0

    def step(self, t, ema, dd, ratio, error):
        if t != self.next_tick:
            raise ValueError("Noncontiguous E-Guard trajectory")
        self.next_tick += 5
        cfg = self.cfg
        raw = max(scalar_cdf(dd, cfg["dd"]), scalar_cdf(ratio, cfg["ratio"]))
        late_rank = scalar_cdf(raw, cfg["dd_peaks"])
        if self.name == "dd_only":
            return late_rank
        rank = scalar_cdf(error, cfg["error"])
        channels = self.history.update(t, ema, rank, cfg["progress_q"], cfg["params"])
        early = channels[NAMES.index(self.name)]
        return max(late_rank, scalar_cdf(early, cfg[self.name]["early_peaks"]))
