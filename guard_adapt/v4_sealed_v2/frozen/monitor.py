"""Shared offline/online CV-OOD features, frozen before Dev evaluation."""
from collections import deque

import numpy as np

from guard_adapt.gate0a_v2 import Channels, midcdf
from guard_adapt.v3.monitor_v3 import threshold

MODELS = ("M1", "M2", "M3")
ALPHA = .15


class PublicChannels:
    def __init__(self, window=25):
        self.window = window
        self.base = Channels()
        self.ema = deque(maxlen=window//5+1)
        self.flat = deque(maxlen=6)
        self.index = 0

    def step(self, t, progress, proprio):
        if t != 5*self.index:
            raise ValueError("Noncontiguous public trajectory")
        self.index += 1
        c = self.base.update(t, progress, proprio)
        ema = self.base.stats.ema
        self.ema.append(ema)
        if t >= max(25,self.window):
            self.flat.append(float(ema - self.ema[0] <= .02))
        return (ema, c["ema_dd"], c["ratio60"], sum(self.flat)/len(self.flat) if self.flat else 0.)


def cdf(x, reference):
    return midcdf(x, reference)


def raw(t, features, cfg):
    ema, dd, ratio, flat = features.T
    eligible = t >= 25
    q = np.asarray(cfg["progress_q20"])
    lag = np.maximum(0., q[np.minimum(t//5,len(q)-1)]-ema)
    velocity = np.maximum(0., cfg["v_ref"]-ema/np.maximum(t,25))
    return dict(dd=dd, ratio=ratio, flat=flat, lag=lag, velocity=velocity, eligible=eligible, t=t)


def inner(values, error, cfg, model):
    sub = {"M1": ("flat",), "M2": ("lag",), "M3": ("velocity","flat")}[model]
    score = cdf(error, cfg["error"])
    for key in sub:
        score = np.minimum(score,cdf(values[key],cfg[key]))
    ok=values["eligible"] if model=="M2" else values["t"]>=max(25,cfg.get("window",25))
    return np.where(ok,score,0.)


def scores(t, features, error, cfg):
    x = raw(t, features, cfg)
    dd = np.maximum(cdf(x["dd"],cfg["dd"]),cdf(x["ratio"],cfg["ratio"]))
    result = {"dd_ratio60":dd, "Bridge-PCA":error, "Elapsed":t}
    for model in MODELS:
        early = cdf(inner(x,error,cfg,model),cfg[model]["early_peaks"])
        result[model] = np.maximum(dd,np.where(x["eligible"] if model=="M2" else t>=max(25,cfg.get("window",25)),early,0.))
    return result


def fit(episodes, window=25):
    ts = [ep["t"] for ep in episodes]
    features = [ep["features"] for ep in episodes]
    q = [float(np.quantile([f[i,0] for f in features if i<len(f)],.2)) for i in range(max(map(len,ts)))]
    velocities = [f[t>=25,0]/t[t>=25] for t,f in zip(ts,features)]
    cfg = dict(progress_q20=q, v_ref=float(np.quantile(np.concatenate(velocities),.20)),alpha=ALPHA,window=window)
    values = [raw(t,f,cfg) for t,f in zip(ts,features)]
    for key in ("dd","ratio"):
        cfg[key] = sorted(float(x[key].max()) for x in values)
    for key in ("flat","lag","velocity"):
        cfg[key] = np.sort(np.concatenate([x[key][x["eligible"]] for x in values])).tolist()
    cfg["error"] = np.sort(np.concatenate([ep["error"] for ep in episodes])).tolist()
    for model in MODELS:
        peaks = [float(inner(x,ep["error"],cfg,model).max()) for x,ep in zip(values,episodes)]
        cfg[model] = dict(early_peaks=sorted(peaks))
    tables = [scores(ep["t"],ep["features"],ep["error"],cfg) for ep in episodes]
    for name in tables[0]:
        ref = sorted(float(tab[name].max()) for tab in tables)
        cfg.setdefault(name,{}).update(reference=ref,tau=337 if name=="Elapsed" else threshold(ref,ALPHA))
    return cfg
