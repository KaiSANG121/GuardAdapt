"""Diagnostic rollouts with dense rescue labels and a private MuJoCo runtime."""
from pathlib import Path
import subprocess
import sys

import numpy as np
from guard_adapt import env_loader


OUT = Path(__file__).resolve().parents[1] / "outputs/guard_adapt_diag"
CADENCE = 5
RESCUE_LIMIT = 120
MIN_REMAINING = 25


class _SimulatorSubprocess:
    """Launch the same vendor environment worker with the diagnostic runtime in every generation."""
    TimeoutExpired = subprocess.TimeoutExpired

    @staticmethod
    def Popen(args, **kwargs):
        args = list(args)
        entry = args.index("-m") + 1
        if args[entry] != "guard_adapt.env_loader":
            raise ValueError(f"Unexpected simulator entry point {args[entry]}")
        args[entry] = "guard_adapt.diag_rollout"
        return subprocess.Popen(args, **kwargs)


def _configure_worker():
    env_loader.OUT = OUT
    env_loader.subprocess = _SimulatorSubprocess


def install_sim_runtime():
    """Call before evaluation or deployment, including when resuming a cell."""
    _configure_worker()
    from guard_adapt import screen_shifts_and_probe as screening
    screening.OUT = OUT


class SmoothedControl:
    """AR(1) actuator perturbation followed by a one-step delay over the rescue window."""
    def __init__(self, seed, last_action):
        self.rng = np.random.default_rng(seed)
        self.error = np.zeros(6, dtype=np.float32)
        self.previous = np.asarray(last_action, dtype=np.float32).copy()

    def step(self, oracle_action):
        self.error = (0.7 * self.error + (1. - 0.7 ** 2) ** 0.5 *
                      self.rng.normal(0., 0.03, 6)).astype(np.float32)
        command = np.asarray(oracle_action, dtype=np.float32).copy()
        command[:6] += self.error
        executed = self.previous
        self.previous = command
        return executed


def deploy(model, row, noisy=False):
    from guard_adapt.gate0a_v2 import FrozenMonitor
    from guard_adapt.interventions import _examples
    from guard_adapt.pilot_data import ident, seed
    from guard_adapt.screen_shifts_and_probe import HORIZON, probe_progress, stable_seed

    monitor = FrozenMonitor()
    takeover = reason = controller = None
    previous = np.array([0.] * 6 + [-1.], dtype=np.float32)
    active = late = False
    auto_frames, auto_actions, human_frames, human_actions = [], [], [], []
    t = 0
    with env_loader.VisualEnv(row, paired=True) as env:
        obs = env.reset()
        while t < HORIZON:
            # The locked monitor was calibrated at five-step replans.
            policy, tap = model.predict(obs, stable_seed("policy", row["seed"], t))
            state = monitor.update(t, probe_progress(tap), obs["observation/state"])
            if active and len(human_actions) >= 20 and state["ema"] > progress_before + 0.08:
                active = False
                reason = "recovered"
            if takeover is None and state["alarm"]:
                takeover = t
                progress_before = state["progress_peak"]
                active = True
                late = HORIZON - t < MIN_REMAINING
                auto_frames.clear()
                auto_actions.clear()
                if noisy:
                    controller = SmoothedControl(seed("noisy-controller", row["seed"]), previous)
            if active:
                count = min(CADENCE, HORIZON - t, RESCUE_LIMIT - len(human_actions))
                for i in range(count):
                    paired_obs, clean = env.paired_observations()
                    if i == 0:
                        # Preserve the oracle's five-step action replan cadence.
                        oracle, _ = model.predict_base(clean, stable_seed("oracle", row["seed"], t))
                    chosen = oracle[i] if controller is None else controller.step(oracle[i])
                    human_frames.append((len(human_actions), paired_obs))
                    obs, success = env.step(chosen)
                    human_actions.append(chosen.copy())
                    t += 1
                    if success:
                        break
                if len(human_actions) == RESCUE_LIMIT:
                    active = False
                    reason = "budget"
            else:
                chosen = policy[:min(CADENCE, HORIZON - t)]
                if takeover is None:
                    auto_frames.append((t, obs))
                obs, success, n = env.step_chunk(chosen)
                if takeover is None:
                    auto_actions.extend(chosen[:n].copy())
                previous = chosen[n - 1].copy()
                t += n
            if success:
                break
    if active:
        reason = "success" if success else "horizon"
    human_steps = len(human_actions)
    assert len(human_frames) == human_steps <= RESCUE_LIMIT
    raw_human = _examples(human_frames, human_actions)
    human = [] if late else raw_human
    autonomous_success = bool(success and takeover is None)
    replay = _examples(auto_frames, auto_actions) if autonomous_success else []
    assert bool(replay) == autonomous_success
    return dict(instance=row, instance_id=ident(row), success=bool(success),
                called=takeover is not None, effective_update=takeover is not None and not late,
                first_alarm=takeover, late_fragment=late, release_reason=reason,
                human_steps=human_steps, steps=t, autonomous_success=autonomous_success,
                raw_human_samples=len(raw_human), human_samples=len(human),
                success_samples=len(replay), sealed_hits=0), human, replay


if __name__ == "__main__":
    _configure_worker()
    env_loader._serve(int(sys.argv[1]), sys.argv[2])
