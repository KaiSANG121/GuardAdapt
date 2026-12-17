"""Verify time indexing and the identical, causal online/offline E-Guard path."""
import numpy as np
import pytest

from .eguard import EGuard, NAMES, early_channels, scores
from .runtime import configure


def test_eguard_causality():
    configure()
    t = np.arange(0, 205, 5)
    rng = np.random.default_rng(32)
    features = rng.random((len(t), 4)).round(1)
    error = rng.random(len(t)).round(1)
    grid = np.linspace(0., 1., 69).tolist()
    cfg = dict(dd=grid, ratio=grid, error=grid, dd_peaks=grid,
               progress_q=[.7] * len(t),
               params=dict(rho=.2, lam=.5, t0=50, cap=200),
               **{name: dict(early_peaks=grid) for name in NAMES})
    original = scores(t, features, error, cfg)
    future_features, future_error = features.copy(), error.copy()
    pivot = 18
    future_features[pivot:, :3] = 1.0 - future_features[pivot:, :3]
    future_error[pivot:] = 1.0 - future_error[pivot:]
    altered = scores(t, future_features, future_error, cfg)
    for name in NAMES:
        np.testing.assert_array_equal(original[name][:pivot], altered[name][:pivot])
        streamed = EGuard(cfg, name)
        values = [streamed.step(int(tick), ema, dd, ratio, err)
                  for tick, (ema, dd, ratio, _), err in zip(t, features, error, strict=True)]
        np.testing.assert_array_equal(values, original[name])
        with pytest.raises(ValueError):
            streamed.step(int(t[-1]), .0, .0, .0, .0)


def test_eguard_window():
    configure()
    t = np.arange(0, 525, 5)
    cfg = dict(rho=.2, lam=.5, t0=50, cap=200)
    curve = np.ones(len(t))
    ema = np.ones(len(t))
    ema[t == 25] = .5
    # The only gap falls out of the six-tick window at 55; E3 still averages it.
    raw, ood, running = early_channels(t, ema, np.ones(len(t)), curve, cfg)
    assert np.all(raw[t < 50] == 0)
    assert np.all(ood[t < 50] == 0)
    assert np.all(running[t < 50] == 0)
    assert raw[t == 50].item() == pytest.approx(.5 / 6)
    assert ood[t == 50].item() == pytest.approx(.625 / 6)
    assert np.all(raw[t >= 55] == 0) and np.all(ood[t >= 55] == 0)
    np.testing.assert_allclose(running[t >= 50], .625 / ((t[t >= 50] - 25) // 5 + 1))
    # A constant stall has the same score at 50 and 520 steps; ignore q after cap.
    curve[t > cfg["cap"]] = 42.
    values = early_channels(t, .5 * np.ones(len(t)), np.ones(len(t)), curve, cfg)
    np.testing.assert_allclose(values[:, t >= 50], np.tile([[.5], [.625], [.625]], (1, sum(t >= 50))))
