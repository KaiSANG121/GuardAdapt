"""Offline-only MuJoCo, OSC, sensor, policy RNG and monitor snapshots at replan boundaries."""
from __future__ import annotations

from collections import deque
import copy
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np

OBSERVABLE = ("_time_since_last_sample", "_current_delay", "_current_observed_value", "_sampled")
MODEL = ("body_pos", "body_quat", "cam_pos", "cam_quat", "site_pos", "site_quat",
         "site_rgba", "geom_pos", "geom_quat", "geom_rgba")


def _attrs(obj, names):
    return {key: copy.deepcopy(getattr(obj, key)) for key in names}


def capture(env, obs, policy, monitor, extra=None):
    import mujoco
    import torch
    from .public_obs import assert_public_obs
    assert_public_obs(obs)
    if (policy is None) != (monitor is None):
        raise ValueError("Offline policy snapshots require both policy and monitor")
    identity = env.p2c_dev_identity
    sim = env.sim
    robot = env.robots[0]
    ctrl = robot.controller
    if ctrl.name != "OSC_POSE":
        raise ValueError("Snapshots must be taken at OSC_POSE boundaries")
    model, data = sim.model._model, sim.data._data
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    integration = np.empty(mujoco.mj_stateSize(model, flags))
    mujoco.mj_getState(model, data, integration, flags)
    controller = _attrs(ctrl, set(vars(ctrl)) - {"sim", "interpolator_pos", "interpolator_ori"})
    interpolators = {}
    for key in ("interpolator_pos", "interpolator_ori"):
        obj = getattr(ctrl, key)
        interpolators[key] = None if obj is None else copy.deepcopy(vars(obj))
    return {
        "version": 2, "scope": "plant_only" if policy is None else "policy_fork", "identity": identity, "obs": copy.deepcopy(obs),
        "flat": sim.get_state().flatten().copy(), "integration": integration,
        "model": {key: getattr(model, key).copy() for key in MODEL},
        "controller": controller, "interpolators": interpolators,
        "buffers": {k: copy.deepcopy(vars(v)) for k, v in vars(robot).items() if k.startswith("recent_")},
        "torques": robot.torques.copy(), "gripper": robot.gripper.current_action.copy(),
        "clock": _attrs(env.env, ("timestep", "cur_time", "done")), "cache": copy.deepcopy(env.env._obs_cache),
        "observables": {k: _attrs(v, OBSERVABLE) for k, v in env.env._observables.items()},
        "object_visual": {k: copy.deepcopy(v.object_properties["vis_site_names"])
                          for k, v in {**env.env.objects_dict, **env.env.fixtures_dict}.items()
                          if "vis_site_names" in getattr(v, "object_properties", {})},
        "rng_py": random.getstate(), "rng_np": np.random.get_state(),
        "rng_torch_sim_cpu": torch.get_rng_state().numpy().copy(), "rng_policy": None if policy is None else policy.get_rng_state(),
        "monitor": None if monitor is None else _attrs(monitor, set(vars(monitor)) - {"stats"}),
        "monitor_stats": None if monitor is None else copy.deepcopy(vars(monitor.stats)), "extra": copy.deepcopy(extra),
    }


def restore(env, snapshot, policy, monitor):
    import mujoco
    import torch
    scope = "plant_only" if policy is None and monitor is None else "policy_fork"
    if (policy is None) != (monitor is None) or snapshot.get("scope") != scope:
        raise ValueError("Cannot restore a calibration-only snapshot as a policy fork or vice versa")
    if snapshot["version"] != 2 or env.p2c_dev_identity != snapshot["identity"]:
        raise ValueError("Offline snapshot belongs to a different episode or format")
    sim = env.sim
    model, data = sim.model._model, sim.data._data
    for k, v in snapshot["model"].items():
        getattr(model, k)[...] = v
    for k, v in snapshot["object_visual"].items():
        env.env.get_object(k).object_properties["vis_site_names"] = copy.deepcopy(v)
    # The wrapper's legacy flat representation omits applied controls, warm start,
    # mocap, etc. Restore the full integration state in addition to the flat state.
    sim.set_state_from_flattened(snapshot["flat"])
    flags = mujoco.mjtState.mjSTATE_INTEGRATION
    mujoco.mj_setState(model, data, snapshot["integration"], flags)
    sim.forward()
    # mj_forward may advance the constraint solver warm start; original step()
    # will call forward itself. Reinstate all integration inputs for the first call.
    mujoco.mj_setState(model, data, snapshot["integration"], flags)
    robot = env.robots[0]
    ctrl = robot.controller
    if ctrl.name != "OSC_POSE":
        raise ValueError("Restore requires the original OSC_POSE controller")
    vars(ctrl).update(copy.deepcopy(snapshot["controller"]))
    for key, fields in snapshot["interpolators"].items():
        obj = getattr(ctrl, key)
        if (obj is None) != (fields is None):
            raise ValueError(f"Incompatible controller interpolator {key}")
        if obj is not None:
            vars(obj).update(copy.deepcopy(fields))
    for k, v in snapshot["buffers"].items():
        vars(getattr(robot, k)).update(copy.deepcopy(v))
    robot.torques = snapshot["torques"].copy()
    robot.gripper.current_action = snapshot["gripper"].copy()
    vars(env.env).update(copy.deepcopy(snapshot["clock"]))
    env.env._obs_cache = copy.deepcopy(snapshot["cache"])
    for name, vals in snapshot["observables"].items():
        vars(env.env._observables[name]).update(copy.deepcopy(vals))
    if monitor is not None:
        vars(monitor).update(copy.deepcopy(snapshot["monitor"]))
        vars(monitor.stats).update(copy.deepcopy(snapshot["monitor_stats"]))
    random.setstate(snapshot["rng_py"])
    np.random.set_state(snapshot["rng_np"])
    torch.set_rng_state(torch.from_numpy(snapshot["rng_torch_sim_cpu"]))
    if policy is not None:
        policy.set_rng_state(snapshot["rng_policy"])
    return copy.deepcopy(snapshot["obs"]), copy.deepcopy(snapshot["extra"])


def save(path, snapshot):
    """Portable data-only NPZ with a typed JSON tree, no Python object unpickling."""
    arrays = {}

    def encode(value):
        if isinstance(value, np.ndarray):
            key = f"a{len(arrays)}"
            arrays[key] = value
            return {"array": key}
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, dict):
            return {"dict": [[k, encode(v)] for k, v in sorted(value.items())]}
        if isinstance(value, deque):
            return {"deque": [encode(v) for v in value], "maxlen": value.maxlen}
        if isinstance(value, tuple):
            return {"tuple": [encode(v) for v in value]}
        if isinstance(value, list):
            return [encode(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise TypeError(f"Unsupported snapshot field {type(value)}")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = json.dumps(encode(snapshot), allow_nan=False, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, schema=tree, **arrays)
    os.replace(f.name, path)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        def decode(value):
            if isinstance(value, list):
                return [decode(v) for v in value]
            if not isinstance(value, dict):
                return value
            if "array" in value:
                return archive[value["array"]]
            if "dict" in value:
                return {k: decode(v) for k, v in value["dict"]}
            if "deque" in value:
                return deque((decode(v) for v in value["deque"]), maxlen=value["maxlen"])
            if "tuple" in value:
                return tuple(decode(v) for v in value["tuple"])
            raise ValueError("Invalid snapshot schema")
        return decode(json.loads(str(archive["schema"])))
