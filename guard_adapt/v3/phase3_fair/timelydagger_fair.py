"""Episode-level timing feedback for the frozen stride-five Bridge detector."""
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

TAU_0 = 80.47368459932825
BETAS = (0.01, 0.03, 0.05)


def rules(beta):
    if beta not in BETAS:
        raise ValueError(f"Unexpected dev beta {beta}")
    return dict(beta=beta, tau_0=TAU_0, tau_min=TAU_0 * 0.5, tau_max=TAU_0 * 1.5,
                smoothing=3, k=226, reversal_dot=-0.01, agreement_max_axis_mae=0.05,
                disagreement_max_axis_mae=0.20, minimum_expert_motion=0.05,
                stall_fraction=0.75, stall_min_step=60)


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_lock(path):
    from guard_adapt.v3.baselines.phase2b_paths import OUT as phase2b
    lock = json.loads(Path(path).read_bytes())
    config = lock["config"]
    if not (lock["status"] == "PASS" and lock["sealed_hits"] == 0 and
            config == rules(config["beta"]) and lock["method_sha256"] == file_sha(__file__) and
            lock["bridge_sha256"] == file_sha(phase2b / "bridge_pca.npz")):
        raise ValueError("TimelyDAgger-Fair dev lock failed validation")
    return config


def _actions(chunk, n):
    actions = np.asarray(chunk, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[0] < n or actions.shape[1] != 7:
        raise ValueError(f"Invalid LIBERO action chunk {actions.shape}")
    taken = actions[:n]
    if not np.isfinite(taken).all():
        raise ValueError("Nonfinite command")
    return taken


def feedback(rec, initial, config):
    if not rec["called"]:
        if initial:
            raise ValueError("Uncalled episode received an oracle action")
        return (0, "autonomous_success", {}) if rec["success"] else (1, "missed_failure", {})

    n = min(5, rec["human_steps"])
    if n < 1 or not initial:
        raise ValueError("An alarm must have an executed oracle command")
    expert = _actions(initial["expert"], n)
    proposed = _actions(initial["proposed"], n)
    axis_mae = np.mean(np.abs(proposed - expert), axis=0)
    previous = initial["previous"]
    dot = None
    if previous is not None:
        dot = float(np.dot(_actions(previous, n)[:, :3].mean(0), expert[:, :3].mean(0)))
    # A constant open/closed gripper alone supplies no evidence of movement.
    expert_motion = float(np.linalg.norm(expert[:, :6], axis=1).mean())
    ratio = float(initial["stall_fraction"])
    stalled = initial["t"] >= config["stall_min_step"] and ratio >= config["stall_fraction"]
    evidence = dict(n=n, axis_mae=axis_mae.tolist(), previous_expert_dot=dot,
                    expert_motion=expert_motion, stall_fraction=ratio, stalled=stalled,
                    bridge_score=initial["score"])
    if dot is not None and dot < config["reversal_dot"]:
        return 1, "direction_reversal", evidence
    if float(axis_mae.max()) >= config["disagreement_max_axis_mae"]:
        return 1, "seven_axis_divergence", evidence
    if stalled or rec["late_fragment"]:
        return 1, "stalled" if stalled else "late_takeover", evidence
    if (rec["success"] and float(axis_mae.max()) < config["agreement_max_axis_mae"]
            and expert_motion > config["minimum_expert_motion"]):
        return -1, "moving_agreement", evidence
    return 0, "inconclusive", evidence


def next_threshold(tau, sign, config):
    if sign not in (-1, 0, 1) or not config["tau_min"] <= tau <= config["tau_max"]:
        raise ValueError(f"Invalid feedback state {tau}, {sign}")
    return min(config["tau_max"], max(config["tau_min"], tau * math.exp(-config["beta"] * sign)))


def deploy(model, row, bridge, tau, config):
    from guard_adapt import diag_rollout, gate0a_v2
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge

    if bridge.basis.shape[0] != config["k"]:
        raise ValueError("Bridge-PCA rank differs from dev lock")
    scorer = Bridge(bridge.mean, bridge.basis)
    chunk = previous = None
    first = {}
    readings = []
    score = None

    class Capture:
        def predict(self, obs, seed):
            nonlocal chunk, previous, score
            actions, features = model.predict(obs, seed)
            _, score = scorer.step(features)
            if not math.isfinite(score):
                raise ValueError("Nonfinite Bridge score")
            previous, chunk = chunk, actions[:5].copy()
            return actions, features

        def predict_base(self, obs, seed):
            actions, features = model.predict_base(obs, seed)
            if "expert" not in first:
                first.update(expert=actions[:5].copy(), proposed=chunk, previous=previous)
            return actions, features

    class Gate(gate0a_v2.FrozenMonitor):
        def update(self, t, probability, state):
            out = super().update(t, probability, state)
            out["alarm"] = score > tau
            if not first:
                readings.append((int(t), score))
                if out["alarm"]:
                    first.update(t=int(t), score=score, stall_fraction=float(sum(self.channels.coupled)) / 12.0)
            return out

    with patch.object(gate0a_v2, "FrozenMonitor", Gate):
        rec, human, success = diag_rollout.deploy(Capture(), row, noisy=False)
    if first.get("t") != rec["first_alarm"]:
        raise ValueError("First takeover and captured evidence differ")
    sign, reason, evidence = feedback(rec, first, config)
    rec.update(threshold_before=tau, threshold_after=next_threshold(tau, sign, config),
               timing_feedback=sign, timing_reason=reason, timing_evidence=evidence,
               pre_takeover_bridge_scores=readings)
    return rec, human, success
