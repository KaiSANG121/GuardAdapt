"""Causal, offset-invariant progress deficits and uncompressed drawdown fusion."""
from collections import deque
import numpy as np
from guard_adapt.v3.monitor_v3 import midcdf
from .monitor import cdf
from .eguard import dd_channel


class NetGain:
    def __init__(self, curve, params):
        self.curve = curve
        self.params = params
        self.next_tick = 0
        self.initial = None
        self.deficits = deque(maxlen=6)

    def step(self, t, ema, error_rank):
        if t != self.next_tick:
            raise ValueError("Expected consecutive replanning ticks from zero")
        self.next_tick += 5
        if t <= 10:
            self.initial = ema if self.initial is None else min(self.initial, ema)
        if t < 25:
            return 0.
        q = self.curve[min(t // 5, len(self.curve) - 1)]
        deficit = max(0., q - (ema - self.initial))
        self.deficits.append((1. + self.params["lam"] * max(0., error_rank - .5)) * deficit)
        return sum(self.deficits)/len(self.deficits) if t >= self.params["t0"] else 0.


def early(ticks, ema, rank, curve, params):
    meter = NetGain(curve, params)
    return np.array([meter.step(int(t), float(p), float(r)) for t,p,r in zip(ticks,ema,rank,strict=True)])


def match_quantiles(values, early_peaks, dd_peaks):
    return np.quantile(dd_peaks, np.clip(cdf(values, early_peaks), 0., 1.))


def scores(ep, error, cfg):
    ch = early(ep["t"], ep["features"][:,0], cdf(error,cfg["error"]), cfg["gain_q"], cfg["params"])
    mapped = match_quantiles(ch,cfg["early_peaks"],cfg["dd_peaks"])
    return np.maximum(dd_channel(ep["features"],cfg), mapped)


class NGGuard:
    def __init__(self,cfg):
        self.cfg=cfg
        self.gain=NetGain(cfg["gain_q"],cfg["params"])
        self.peaks=np.asarray(cfg["dd_peaks"])

    def step(self,t,ema,dd,ratio,error):
        cfg=self.cfg
        raw=max(midcdf(dd,cfg["dd"]),midcdf(ratio,cfg["ratio"]))
        ev=self.gain.step(t,ema,midcdf(error,cfg["error"]))
        mapped=float(np.quantile(self.peaks,midcdf(ev,cfg["early_peaks"])))
        return max(raw,mapped)
