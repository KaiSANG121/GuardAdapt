"""Causal progress and kinematic risk at the five-step replan cadence."""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from p2c.common.monitor import Statistics

OUT = Path(__file__).resolve().parents[1] / "outputs/guard_adapt_gate0"
SINGLES = ("max_stall", "ema_dd")
FUSIONS = ("dd_stall", "dd_soft", "dd_ratio60")


class Channels:
    """EMA and kinematic signals. All windows use current and preceding public observations."""
    def __init__(self):
        self.stats = Statistics()
        self.window = deque(maxlen=7)
        self.coupled = deque(maxlen=12)
        self.soft = 0.0

    def update(self, step, probability, proprio):
        xyz = np.asarray(proprio, dtype=np.float64)
        if xyz.shape != (8,) or not np.isfinite(xyz).all():
            raise ValueError("Expected finite public proprio of shape (8,)")
        drawdown, stall, _, _ = self.stats.update(step, float(probability))
        self.window.append((self.stats.ema, xyz[:3].copy()))
        old_stuck = False
        if len(self.window) == self.window.maxlen:
            flat = self.stats.ema - self.window[0][0] <= 0.02
            net = np.linalg.norm(self.window[-1][1] - self.window[0][1])
            positions = [entry[1] for entry in self.window]
            length = np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()
            ratio = length / (net + 0.01)
            old_stuck = flat and (net < 0.03 or ratio > 2.5)
            if flat:
                self.soft += 7.5 if net < 0.05 or ratio > 2.5 else 5.0
            else:
                self.soft = 0.0
        self.coupled.append(old_stuck)
        ratio60 = sum(self.coupled) / 12.0 if step >= 60 else 0.0
        return dict(ema_dd=drawdown, max_stall=stall, soft=self.soft, ratio60=ratio60)


def midcdf(x, reference):
    """Empirical mid-distribution F(x-) + 0.5*P(X=x); unique observations have rank (r-0.5)/n."""
    left = np.searchsorted(reference, x, side="left")
    right = np.searchsorted(reference, x, side="right")
    return (left + right) / (2.0 * len(reference))


def risk(channels, config):
    kind = config["kind"]
    if kind in SINGLES:
        return channels[kind]
    return np.maximum(midcdf(channels["ema_dd"], config["d_reference"]),
                      midcdf(channels[config["second_channel"]], config["s_reference"]))


@lru_cache(maxsize=1)
def selected_config():
    with (OUT / "gate0a_v2_report.json").open() as f:
        return json.load(f)["frozen_monitor"]


class FrozenMonitor:
    """One instance per episode. Never consumes terminal labels or oracle state."""
    def __init__(self, config=None):
        self.config = config if config is not None else selected_config()
        self.channels = Channels()
        self.first_alarm = None
        self.peak_risk = float("-inf")

    def update(self, step, probability, proprio):
        values = self.channels.update(step, probability, proprio)
        score = float(risk(values, self.config))
        threshold = self.config["threshold"]
        alarm = score > threshold
        self.peak_risk = max(self.peak_risk, score)
        if alarm and self.first_alarm is None:
            self.first_alarm = int(step)
        return dict(score=score, alarm=alarm, threshold=threshold, peak_risk=self.peak_risk,
                    ema=self.channels.stats.ema, progress_peak=self.channels.stats.peak,
                    drawdown=values["ema_dd"], stall=values["max_stall"])

