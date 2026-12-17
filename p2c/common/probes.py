"""Portable frozen progress readouts; no policy, RNG, or terminal outcomes."""
from pathlib import Path

import numpy as np


def unit_features(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim not in (1, 2) or x.shape[-1] != 2048 or not np.isfinite(x).all():
        raise ValueError("Expected finite pooled features of width 2048")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def sigmoid(x):
    return np.exp(-np.logaddexp(np.float32(0), -x))


class Readouts:
    def __init__(self, linear_path, distill_path=None):
        with np.load(Path(linear_path), allow_pickle=False) as ck:
            if str(ck["feature"]) != "z_minus4_mean" or str(ck["name"]) != "P-Linear":
                raise ValueError("Expected frozen M0 z_minus4_mean P-Linear")
            self.linear_weight = ck["net.weight"][0]
            self.linear_bias = ck["net.bias"][0]
            self.splits_sha256 = str(ck["splits_sha256"])
        self.distill_feature = None
        if distill_path is not None:
            with np.load(Path(distill_path), allow_pickle=False) as ck:
                if str(ck["name"]) != "P-Distill-v2" or str(ck["splits_sha256"]) != self.splits_sha256:
                    raise ValueError("Unexpected distill checkpoint or split")
                self.distill_feature = str(ck["feature"])
                self.w1, self.b1 = ck["fc1.weight"], ck["fc1.bias"]
                self.w2, self.b2 = ck["fc2.weight"][0], ck["fc2.bias"][0]

    def score(self, features):
        if "z_minus4_mean" in features:
            minus4 = features["z_minus4_mean"]
        else:
            minus4 = np.asarray(features["z_mid_mean"])[..., 1, :]
        x = unit_features(minus4)
        raw = x @ self.linear_weight + self.linear_bias
        out = {"p_lin_raw": raw, "p_lin_clamped": np.clip(raw, 0., 1.)}
        if self.distill_feature is not None:
            z = x if self.distill_feature == "z_minus4_mean" else unit_features(features[self.distill_feature])
            h = z @ self.w1.T + self.b1
            logit = (h * sigmoid(h)) @ self.w2 + self.b2
            out.update(p_distill_logit=logit, p_distill=sigmoid(logit))
        return {k:float(v) for k, v in out.items()} if x.ndim == 1 else out

