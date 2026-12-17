"""Causal simulated operator and terminal-success replay collection."""
import numpy as np

from guard_adapt.env_loader import VisualEnv
from guard_adapt.gate0a_v2 import FrozenMonitor
from guard_adapt.pilot_data import ident, seed
from guard_adapt.screen_shifts_and_probe import HORIZON, probe_progress, stable_seed


def _examples(frames, actions):
    # Plan at the public five-step cadence. Targets span up to ten executed
    # actions, and end exactly at the segment boundary or terminal success.
    return [(obs, np.asarray(actions[i:i+10],dtype=np.float32).copy()) for i,obs in frames]


def deploy(model, row, noisy=False):
    monitor = FrozenMonitor()
    key = ident(row)
    rng = np.random.default_rng(seed("noisy-controller",row["seed"]))
    # A single short intervention per independent deployment episode.
    human_steps = 0
    takeover = None
    active = False
    progress_before = 0.
    previous = np.zeros(7,dtype=np.float32)
    previous[-1] = -1.
    auto_frames, auto_actions, human_frames, human_actions = [],[],[],[]
    end_reason = None
    with VisualEnv(row, paired=True) as env:
        obs = env.reset()
        t = 0
        while t < HORIZON:
            policy_actions,tap = model.predict(obs,stable_seed("policy",row["seed"],t))
            p = probe_progress(tap)
            alarm = monitor.update(t,p,obs["observation/state"])
            if active and human_steps >= 20 and alarm["ema"] > progress_before + .08:
                active = False
                end_reason = "recovered"
            if takeover is None and alarm["alarm"]:
                takeover = t
                active = True
                progress_before = alarm["progress_peak"]
                auto_frames.clear()
                auto_actions.clear()
            if active:
                paired_obs, clean = env.paired_observations()
                oracle_actions,_ = model.predict_base(clean, stable_seed("oracle",row["seed"],t))
                chosen = oracle_actions[:5].copy()
                human_frames.append((human_steps,paired_obs))
                if noisy:
                    chosen[:,:6] += rng.normal(0,.05,(len(chosen),6)).astype(np.float32)
                    # One-step actuator latency carries across replan boundaries.
                    delayed = np.concatenate((previous[None],chosen[:-1]),axis=0)
                    previous = chosen[-1].copy()
                    chosen = delayed
            else:
                chosen = policy_actions[:5].copy()
                if takeover is None:
                    auto_frames.append((t,obs))
            obs, success, advanced = env.step_chunk(chosen)
            executed = chosen[:advanced].copy()
            if active:
                human_actions.extend(executed)
                human_steps += advanced
                if human_steps >= 80:
                    active = False
                    end_reason = "budget"
            elif takeover is None:
                auto_actions.extend(executed)
                previous = executed[-1].copy()
            t += advanced
            if success:
                break
    if active:
        end_reason = "success" if success else "horizon"
    human = _examples(human_frames,human_actions)
    autonomous_success = bool(success and takeover is None)
    replay = _examples(auto_frames,auto_actions) if autonomous_success else []
    assert bool(replay) == autonomous_success and human_steps <= 80
    return {"instance":row,"instance_id":key,"success":bool(success),"called":takeover is not None,
            "first_alarm":takeover,"human_steps":human_steps,"steps":t,"release_reason":end_reason,
            "autonomous_success":autonomous_success,"human_samples":len(human),
            "success_samples":len(replay),"sealed_hits":0}, human, replay

