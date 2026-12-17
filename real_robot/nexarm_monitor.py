"""Standalone real-robot safety monitor for NexArm GuardAdapt (Stage 2 Step 1).

Self-contained implementation (no external `p2c` or `sklearn` dependencies) of:
- `PLinearProbe`: Ridge progress probe over Layer-15 masked-mean features with
  5-fold episode-grouped cross-validation.
- `BridgePCAMonitor`: PCA subspace reconstruction residual monitor over Layer-15
  features.
- `NexArmChannels`: Kinematic (5-DoF joint radians) + progress-derivative monitor
  channels (`dd_ratio60`, `dd_soft`, `kin_dd_soft`, `max_stall`, `ema_dd`),
  with optional `completion_ema_gate` to prevent false alarms while idling after
  task completion.
- Conformal calibration (`midcdf`, `conformal_threshold`, `OnlineACI`) and unified
  `NexArmMonitor` wrapper for offline replay and online deployment.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

TICK_TO_RAD: float = (2.0 * math.pi) / 4095.0
ARM_DOF: int = 5  # NexArm joints 0..4 are arm joints; index 5 is gripper


def midcdf(x: float, sorted_ref: Sequence[float]) -> float:
    """Randomized-tie smoothed conformal p-value / empirical mid-CDF in [0, 1]."""
    n = len(sorted_ref)
    if n == 0:
        return 0.5
    lo = bisect_left(sorted_ref, x)
    hi = bisect_right(sorted_ref, x)
    return (lo + hi) / (2.0 * n)


def conformal_threshold(sorted_ref: Sequence[float], alpha: float) -> float:
    """Finite-sample split conformal quantile threshold.

    Alarm condition is strictly `score > threshold`.
    """
    n = len(sorted_ref)
    if n == 0:
        return math.inf
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank <= 0:
        return -math.inf
    if rank > n:
        return math.inf
    return float(sorted_ref[rank - 1])


@dataclass
class OnlineACI:
    """Adaptive Conformal Inference (Gibbs & Candes) threshold controller."""

    sorted_ref: List[float]
    target_alpha: float = 0.10
    gamma: float = 0.05
    alpha_t: float = field(init=False)
    history: List[Tuple[float, float, bool]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.sorted_ref = sorted(float(v) for v in self.sorted_ref)
        self.alpha_t = float(self.target_alpha)

    def current_threshold(self) -> float:
        return conformal_threshold(self.sorted_ref, self.alpha_t)

    def step(self, score: float) -> Tuple[bool, float, float]:
        """Evaluate score against current threshold and update alpha_t."""
        thresh = self.current_threshold()
        alarm = bool(score > thresh)
        err = 1.0 if alarm else 0.0
        self.history.append((float(score), float(thresh), alarm))
        self.alpha_t = min(1.0, max(0.0, self.alpha_t + self.gamma * (self.target_alpha - err)))
        return alarm, thresh, self.alpha_t


@dataclass
class ProgressStats:
    """Per-step monitor telemetry for an episode."""

    step: int
    progress: float
    ema: float
    dd: float
    net_rad: float
    active: bool
    dd_ratio60: float
    dd_soft: float
    kin_dd_soft: float
    max_stall: int
    ema_dd: float
    pca_err: float


class NexArmChannels:
    """Tracks progress dynamics & 5-DoF kinematic motion across replan steps."""

    def __init__(
        self,
        ema_alpha: float = 0.25,
        dd_thresh: float = 0.005,
        net_rad_thresh: float = 0.03,
        completion_ema_gate: float = 0.85,
        min_steps: int = 8,
        window: int = 60,
        dd_vel_alpha: float = 0.25,
    ) -> None:
        self.ema_alpha = float(ema_alpha)
        self.dd_thresh = float(dd_thresh)
        self.net_rad_thresh = float(net_rad_thresh)
        self.completion_ema_gate = float(completion_ema_gate)
        self.min_steps = int(min_steps)
        self.window = int(window)
        self.dd_vel_alpha = float(dd_vel_alpha)
        self.reset()

    def reset(self) -> None:
        self.step_count: int = 0
        self.ema: Optional[float] = None
        self.prev_ema: Optional[float] = None
        self.prev_state: Optional[np.ndarray] = None
        self.dd_vel_ema: float = 0.0
        self.active_stalls: List[float] = []
        self.active_softs: List[float] = []
        self.active_kin_softs: List[float] = []
        self.cur_stall_run: int = 0
        self.max_stall_run: int = 0
        self.pca_errs: List[float] = []
        self.history: List[ProgressStats] = []

    def update(
        self,
        progress: float,
        state: Optional[np.ndarray] = None,
        pca_err: float = 0.0,
    ) -> ProgressStats:
        p = float(np.clip(progress, 0.0, 1.0))
        if self.ema is None:
            self.ema = p
            dd = 0.0
        else:
            self.prev_ema = self.ema
            self.ema = self.ema_alpha * p + (1.0 - self.ema_alpha) * self.ema
            dd = self.ema - self.prev_ema

        if state is not None:
            arr = np.asarray(state, dtype=np.float64).reshape(-1)
            if self.prev_state is not None and arr.size >= ARM_DOF:
                diff = (arr[:ARM_DOF] - self.prev_state[:ARM_DOF]) * TICK_TO_RAD
                net_rad = float(np.linalg.norm(diff))
            else:
                net_rad = 0.0
            self.prev_state = arr.copy()
        else:
            net_rad = 0.0

        # Active monitoring begins after initial step and stops if task is deemed near-complete.
        active = (self.step_count >= 1) and (self.ema < self.completion_ema_gate)
        if active:
            is_stall = 1.0 if (dd < self.dd_thresh) else 0.0
            soft = float(np.clip((self.dd_thresh - dd) / max(self.dd_thresh, 1e-6), 0.0, 1.0))
            if state is not None and self.net_rad_thresh > 0.0:
                kin_factor = float(
                    np.clip((self.net_rad_thresh - net_rad) / self.net_rad_thresh, 0.0, 1.0)
                )
                kin_soft = 0.5 * soft + 0.5 * soft * kin_factor
            else:
                kin_soft = soft

            self.active_stalls.append(is_stall)
            self.active_softs.append(soft)
            self.active_kin_softs.append(kin_soft)
            self.dd_vel_ema = self.dd_vel_alpha * dd + (1.0 - self.dd_vel_alpha) * self.dd_vel_ema

            if is_stall > 0.5:
                self.cur_stall_run += 1
                if self.cur_stall_run > self.max_stall_run:
                    self.max_stall_run = self.cur_stall_run
            else:
                self.cur_stall_run = 0

        self.pca_errs.append(float(pca_err))

        n_act = len(self.active_stalls)
        if n_act < self.min_steps:
            dd_ratio60 = 0.0
            dd_soft = 0.0
            kin_dd_soft = 0.0
            ema_dd_score = 0.0
        else:
            w = self.window
            dd_ratio60 = float(np.mean(self.active_stalls[-w:]))
            dd_soft = float(np.mean(self.active_softs[-w:]))
            kin_dd_soft = float(np.mean(self.active_kin_softs[-w:]))
            ema_dd_score = float(-self.dd_vel_ema)

        stats = ProgressStats(
            step=self.step_count,
            progress=p,
            ema=float(self.ema),
            dd=float(dd),
            net_rad=float(net_rad),
            active=active,
            dd_ratio60=dd_ratio60,
            dd_soft=dd_soft,
            kin_dd_soft=kin_dd_soft,
            max_stall=int(self.max_stall_run if n_act >= self.min_steps else 0),
            ema_dd=ema_dd_score,
            pca_err=float(pca_err),
        )
        self.history.append(stats)
        self.step_count += 1
        return stats

    def episode_scores(self) -> Dict[str, float]:
        """Max-over-episode scores (matching online first-alarm triggering) and mean PCA error."""
        if not self.history:
            return {
                "dd_ratio60": 0.0,
                "dd_soft": 0.0,
                "kin_dd_soft": 0.0,
                "max_stall": 0.0,
                "ema_dd": 0.0,
                "bridge_pca_mean": 0.0,
                "bridge_pca_max": 0.0,
                "elapsed_steps": 0.0,
            }
        return {
            "dd_ratio60": float(max(s.dd_ratio60 for s in self.history)),
            "dd_soft": float(max(s.dd_soft for s in self.history)),
            "kin_dd_soft": float(max(s.kin_dd_soft for s in self.history)),
            "max_stall": float(max(s.max_stall for s in self.history)),
            "ema_dd": float(max(s.ema_dd for s in self.history)),
            "bridge_pca_mean": float(np.mean([s.pca_err for s in self.history])),
            "bridge_pca_max": float(max(s.pca_err for s in self.history)),
            "elapsed_steps": float(len(self.history)),
        }


class PLinearProbe:
    """Ridge regression progress probe in [0, 1] over Layer-15 hidden representations."""

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        mean: np.ndarray,
        alpha: float = 100.0,
        cv_r2: float = 0.0,
        cv_mae: float = 0.0,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        self.bias = float(bias)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.alpha = float(alpha)
        self.cv_r2 = float(cv_r2)
        self.cv_mae = float(cv_mae)

    @staticmethod
    def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float, np.ndarray]:
        X64 = np.asarray(X, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64).reshape(-1)
        mean_x = X64.mean(axis=0)
        mean_y = float(y64.mean())
        Xc = X64 - mean_x
        yc = y64 - mean_y
        n, d = Xc.shape
        # Use dual (N x N) solve when N < D, else primal (D x D) solve.
        if n < d:
            gram = Xc @ Xc.T
            gram[np.diag_indices(n)] += alpha
            dual_coef = np.linalg.solve(gram, yc)
            w = Xc.T @ dual_coef
        else:
            xtx = Xc.T @ Xc
            xtx[np.diag_indices(d)] += alpha
            w = np.linalg.solve(xtx, Xc.T @ yc)
        return w.astype(np.float32), mean_y, mean_x.astype(np.float32)

    @staticmethod
    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot <= 1e-12:
            return 0.0
        return 1.0 - ss_res / ss_tot

    @classmethod
    def fit_cv(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        episode_ids: np.ndarray,
        alphas: Sequence[float] = (1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
        n_folds: int = 5,
    ) -> Tuple["PLinearProbe", np.ndarray, Dict[float, Dict[str, float]]]:
        """Fit via episode-grouped CV on Clean demos and return (probe, oof_preds, cv_table)."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        episode_ids = np.asarray(episode_ids)
        unique_eps = np.unique(episode_ids)
        if len(unique_eps) < n_folds:
            n_folds = max(2, len(unique_eps))

        fold_map = {ep: idx % n_folds for idx, ep in enumerate(unique_eps)}
        sample_folds = np.array([fold_map[ep] for ep in episode_ids], dtype=np.int64)

        cv_table: Dict[float, Dict[str, float]] = {}
        best_alpha = float(alphas[0])
        best_r2 = -math.inf
        best_oof = np.zeros_like(y)

        for alpha in alphas:
            oof = np.zeros_like(y)
            for f in range(n_folds):
                tr_mask = sample_folds != f
                va_mask = sample_folds == f
                w, b, mean_x = cls._fit_ridge(X[tr_mask], y[tr_mask], float(alpha))
                pred = (X[va_mask].astype(np.float64) - mean_x.astype(np.float64)) @ w.astype(np.float64) + b
                oof[va_mask] = np.clip(pred, 0.0, 1.0)
            r2 = cls._r2(y, oof)
            mae = float(np.mean(np.abs(y - oof)))
            cv_table[float(alpha)] = {"r2": float(r2), "mae": mae}
            if r2 > best_r2:
                best_r2 = r2
                best_alpha = float(alpha)
                best_oof = oof

        w_full, b_full, mean_full = cls._fit_ridge(X, y, best_alpha)
        best_mae = float(np.mean(np.abs(y - best_oof)))
        probe = cls(
            weights=w_full,
            bias=b_full,
            mean=mean_full,
            alpha=best_alpha,
            cv_r2=best_r2,
            cv_mae=best_mae,
        )
        return probe, best_oof.astype(np.float32), cv_table

    def predict(self, z: np.ndarray) -> np.ndarray | float:
        arr = np.asarray(z, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        pred = (arr - self.mean[None, :]) @ self.weights + self.bias
        pred = np.clip(pred, 0.0, 1.0)
        return float(pred[0]) if single else pred.astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            weights=self.weights,
            bias=np.array([self.bias], dtype=np.float64),
            mean=self.mean,
            alpha=np.array([self.alpha], dtype=np.float64),
            cv_r2=np.array([self.cv_r2], dtype=np.float64),
            cv_mae=np.array([self.cv_mae], dtype=np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PLinearProbe":
        d = np.load(Path(path))
        return cls(
            weights=d["weights"],
            bias=float(d["bias"][0]),
            mean=d["mean"],
            alpha=float(d["alpha"][0]),
            cv_r2=float(d["cv_r2"][0]),
            cv_mae=float(d["cv_mae"][0]),
        )


class BridgePCAMonitor:
    """PCA subspace reconstruction residual monitor over Layer-15 features."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, n_components: int) -> None:
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.components = np.asarray(components, dtype=np.float32)
        self.n_components = int(n_components)

    @classmethod
    def fit(cls, X: np.ndarray, n_components: int = 32) -> "BridgePCAMonitor":
        X64 = np.asarray(X, dtype=np.float64)
        mean = X64.mean(axis=0)
        Xc = X64 - mean
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(int(n_components), vt.shape[0])
        return cls(mean=mean.astype(np.float32), components=vt[:k].astype(np.float32), n_components=k)

    def reconstruction_error(self, z: np.ndarray) -> np.ndarray | float:
        arr = np.asarray(z, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        centered = arr - self.mean[None, :]
        proj = (centered @ self.components.T) @ self.components
        err = np.linalg.norm(centered - proj, axis=1)
        return float(err[0]) if single else err.astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            mean=self.mean,
            components=self.components,
            n_components=np.array([self.n_components], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "BridgePCAMonitor":
        d = np.load(Path(path))
        return cls(
            mean=d["mean"],
            components=d["components"],
            n_components=int(d["n_components"][0]),
        )


class NexArmMonitor:
    """Unified offline/online GuardAdapt safety monitor for NexArm."""

    def __init__(
        self,
        probe: PLinearProbe,
        pca: Optional[BridgePCAMonitor],
        channel_kwargs: Dict[str, Any],
        metric_name: str,
        sorted_ref: Sequence[float],
        alpha: float = 0.10,
        use_aci: bool = False,
        aci_gamma: float = 0.05,
        pca_ref: Optional[Sequence[float]] = None,
    ) -> None:
        self.probe = probe
        self.pca = pca
        self.channel_kwargs = dict(channel_kwargs)
        self.channels = NexArmChannels(**self.channel_kwargs)
        self.metric_name = str(metric_name)
        self.sorted_ref = sorted(float(v) for v in sorted_ref)
        self.pca_sorted_ref = sorted(float(v) for v in pca_ref) if pca_ref else []
        self.alpha = float(alpha)
        self.use_aci = bool(use_aci)
        self.aci_gamma = float(aci_gamma)
        self.threshold = conformal_threshold(self.sorted_ref, self.alpha)
        self.pca_threshold = (
            conformal_threshold(self.pca_sorted_ref, self.alpha) if self.pca_sorted_ref else math.inf
        )
        self.aci = OnlineACI(self.sorted_ref, target_alpha=self.alpha, gamma=self.aci_gamma) if use_aci else None
        self.triggered = False
        self.trigger_step: Optional[int] = None

    def reconfigure(
        self,
        *,
        metric_name: Optional[str] = None,
        alpha: Optional[float] = None,
        sorted_ref: Optional[Sequence[float]] = None,
        pca_ref: Optional[Sequence[float]] = None,
        use_aci: Optional[bool] = None,
    ) -> None:
        if metric_name is not None:
            self.metric_name = str(metric_name)
        if alpha is not None:
            self.alpha = float(alpha)
        if sorted_ref is not None:
            self.sorted_ref = sorted(float(v) for v in sorted_ref)
        if pca_ref is not None:
            self.pca_sorted_ref = sorted(float(v) for v in pca_ref)
        if use_aci is not None:
            self.use_aci = bool(use_aci)
        self.threshold = conformal_threshold(self.sorted_ref, self.alpha)
        self.pca_threshold = (
            conformal_threshold(self.pca_sorted_ref, self.alpha) if self.pca_sorted_ref else math.inf
        )
        self.aci = OnlineACI(self.sorted_ref, target_alpha=self.alpha, gamma=self.aci_gamma) if self.use_aci else None
        self.reset_episode()

    def reset_episode(self) -> None:
        self.channels.reset()
        self.triggered = False
        self.trigger_step = None

    def _extract_metric(self, stats: ProgressStats) -> float:
        if self.metric_name == "dd_ratio60":
            return stats.dd_ratio60
        if self.metric_name == "dd_soft":
            return stats.dd_soft
        if self.metric_name == "kin_dd_soft":
            return stats.kin_dd_soft
        if self.metric_name == "max_stall":
            return float(stats.max_stall)
        if self.metric_name == "ema_dd":
            return stats.ema_dd
        if self.metric_name == "bridge_pca_mean":
            return float(np.mean([s.pca_err for s in self.channels.history]))
        if self.metric_name == "bridge_pca_max":
            return stats.pca_err
        raise ValueError(f"Unknown metric_name: {self.metric_name}")

    def step(
        self,
        z: Optional[np.ndarray] = None,
        *,
        progress_override: Optional[float] = None,
        state: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if progress_override is not None:
            p = float(progress_override)
        elif z is not None:
            p = float(self.probe.predict(z))
        else:
            raise ValueError("Either z or progress_override must be provided")

        pca_err = float(self.pca.reconstruction_error(z)) if (self.pca is not None and z is not None) else 0.0
        stats = self.channels.update(p, state=state, pca_err=pca_err)
        score = self._extract_metric(stats)
        pval = 1.0 - midcdf(score, self.sorted_ref)
        pca_mean = float(np.mean(self.channels.pca_errs)) if self.channels.pca_errs else 0.0
        pca_alarm = bool(self.pca_sorted_ref and (pca_mean > self.pca_threshold))

        thresh = self.aci.current_threshold() if self.aci is not None else self.threshold
        step_alarm = bool(score > thresh)
        if step_alarm and not self.triggered:
            self.triggered = True
            self.trigger_step = stats.step

        return {
            "step": stats.step,
            "progress": stats.progress,
            "ema": stats.ema,
            "dd": stats.dd,
            "net_rad": stats.net_rad,
            "active": stats.active,
            "metric": self.metric_name,
            "score": float(score),
            "threshold": float(thresh),
            "pvalue": float(pval),
            "alarm": step_alarm,
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
            "pca_err": pca_err,
            "pca_mean": pca_mean,
            "pca_threshold": float(self.pca_threshold),
            "pca_alarm": pca_alarm,
        }

    def end_episode(self, episode_score: Optional[float] = None) -> None:
        if self.aci is not None:
            sc = float(episode_score) if episode_score is not None else self.channels.episode_scores()[self.metric_name]
            self.aci.step(sc)

    @classmethod
    def from_dir(cls, cal_dir: str | Path, metric_override: Optional[str] = None, alpha_override: Optional[float] = None) -> "NexArmMonitor":
        root = Path(cal_dir)
        cfg = json.loads((root / "monitor_config.json").read_text())
        probe = PLinearProbe.load(root / cfg.get("probe_file", "p_linear.npz"))
        pca_path = root / cfg.get("pca_file", "bridge_pca.npz")
        pca = BridgePCAMonitor.load(pca_path) if pca_path.exists() else None
        metric = metric_override or cfg["recommended_metric"]
        alpha = float(alpha_override if alpha_override is not None else cfg["alpha"])
        ref = cfg["references"][metric]
        pca_ref = cfg["references"].get("bridge_pca_mean")
        return cls(
            probe=probe,
            pca=pca,
            channel_kwargs=cfg["channel_kwargs"],
            metric_name=metric,
            sorted_ref=ref,
            alpha=alpha,
            use_aci=bool(cfg.get("use_aci", False)),
            aci_gamma=float(cfg.get("aci_gamma", 0.05)),
            pca_ref=pca_ref,
        )
