"""Published LIBERO-Plus variants, reproducible resets, and the OpenPI observation boundary."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
PLUS = ROOT / "vendor/LIBERO-plus/libero/libero"
RAW_SENSORS = frozenset(("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                         "robot0_eef_quat", "robot0_gripper_qpos"))
POLICY_FIELDS = frozenset(("observation/image", "observation/wrist_image", "observation/state", "prompt"))


@lru_cache(maxsize=1)
def published():
    data = json.loads((PLUS / "benchmark/task_classification.json").read_text())
    return {suite: {r["name"]: r for r in rows} for suite, rows in data.items()}


@lru_cache(maxsize=1024)
def variant_files(suite, name):
    if suite not in ("libero_10", "libero_spatial", "libero_goal") or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"Invalid variant {suite}/{name}")
    raw_bddl = PLUS / "bddl_files" / suite / f"{name}.bddl"
    init_root = PLUS / "init_files"
    item = published()[suite].get(name)
    if item is None:
        if not (init_root / suite / f"{name}.pruned_init").is_file():
            raise ValueError(f"Unknown clean variant {suite}/{name}")
        subset = "clean"
        original = ROOT / "vendor/LIBERO-openpi/libero/libero"
        raw_bddl = original / "bddl_files" / suite / f"{name}.bddl"
        init_root = original / "init_files"
    else:
        subset = {"Objects Layout": "layout", "Robot Initial States": "init_state",
                  "Camera Viewpoints": "camera"}[item["category"]]
    base = name.partition("_view_")[0]
    underlying = PLUS / "bddl_files" / suite / f"{base}.bddl"
    if subset == "clean":
        underlying = raw_bddl
    if subset == "layout":
        initial = init_root / "libero_newobj" / suite / f"{name}.pruned_init"
    else:
        initial = init_root / suite / f"{base}.pruned_init"
    if not underlying.is_file() or not initial.is_file():
        raise FileNotFoundError((underlying, initial))
    return raw_bddl, underlying, initial, subset


def make_env(suite, variant_name, resolution=256):
    from sim_engines import activate, track
    virtual_file, actual_file, _, subset = variant_files(suite, variant_name)
    activate("original" if subset=="clean" else "plus")
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import get_problem_info
    env = OffScreenRenderEnv(bddl_file_name=str(virtual_file), camera_heights=resolution,
                             camera_widths=resolution, hard_reset=False, ignore_done=True)
    env.probe_variant = (suite, variant_name)
    track(env)
    prompt = get_problem_info(str(actual_file))["language_instruction"]
    if not prompt or prompt != env.language_instruction:
        env.close()
        raise ValueError(f"BDDL prompt mismatch for {suite}/{variant_name}")
    return env, prompt


@lru_cache(maxsize=64)
def load_states(initial):
    import torch
    # The pinned repository stores NumPy arrays in torch archives.
    reconstruct = np._core.multiarray._reconstruct
    allowed = [reconstruct, (reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray,
               np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType]
    with torch.serialization.safe_globals(allowed):
        array = np.asarray(torch.load(initial, map_location="cpu", weights_only=True))
    if array.ndim == 1:
        array = array[None]
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError(f"Invalid saved state in {initial}")
    return array


def reset_variant(env, suite, variant_name, init_index, seed):
    """Initialize the simulator. No simulator state is exported to the policy."""
    from robosuite.utils.errors import RandomizationError
    if env.probe_variant != (suite, variant_name):
        raise ValueError("Cannot reset an environment to a different variant")
    _, _, initial, subset = variant_files(suite, variant_name)
    states = load_states(initial)
    if not 0 <= init_index < len(states):
        raise IndexError(f"Invalid initial state {init_index} of {len(states)}")
    env.seed(seed)
    # The upstream wrapper swallows every exception in a finally/continue loop.
    # None of the four subsets uses the wrapper's image-noise transform on reset.
    for _ in range(20):
        try:
            env.env.reset()
            break
        except RandomizationError:
            continue
    else:
        raise RuntimeError(f"Could not reset {suite}/{variant_name} after 20 placement samples")
    state = np.array(states[init_index], copy=True)
    nq, nv = env.sim.model.nq, env.sim.model.nv
    if len(state) != 1 + nq + nv:
        raise ValueError(f"Authored state does not match variant geometry for {variant_name}")
    if subset == "init_state":
        number = re.search(r"_initstate_(\d+)$", variant_name).group(1)
        robot = env.robots[0]
        if not type(robot.robot_model).__name__.endswith("Panda" + number):
            raise ValueError(f"Wrong published Panda model for {variant_name}")
        joints = np.asarray(robot._ref_joint_pos_indexes, dtype=int)
        expected = np.asarray(robot.robot_model.init_qpos)
        # Full-state restoration otherwise reverts these seven joints to the
        # unperturbed arm. Keep the archived object, gripper and fixture state.
        state[1 + joints] = expected
        state[1 + nq + np.asarray(robot._ref_joint_vel_indexes, dtype=int)] = 0
    raw = env.set_init_state(state)
    if subset == "init_state" and not np.allclose(env.sim.data.qpos[joints], expected, rtol=0, atol=1e-10):
        raise ValueError("Restored snapshot lost the requested initial arm pose")
    return raw


def public_observation(raw, prompt):
    from openpi_client import image_tools
    sensors = {key: raw[key] for key in RAW_SENSORS}
    if set(sensors) != RAW_SENSORS or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Invalid observation sensors or task instruction")
    quat = np.asarray(sensors["robot0_eef_quat"], dtype=np.float64)
    w = np.clip(quat[3], -1., 1.)
    den = math.sqrt(1. - w*w)
    axis = np.zeros(3) if math.isclose(den, 0.) else quat[:3] * (2. * math.acos(w)) / den
    state = np.concatenate((sensors["robot0_eef_pos"], axis, sensors["robot0_gripper_qpos"]))
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite eight-dimensional proprioception")
    def camera(key):
        frame = sensors[key]
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] != frame.shape[1]:
            raise ValueError(f"Invalid square RGB camera {key}")
        rotated = np.ascontiguousarray(frame[::-1, ::-1])
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(rotated,224,224))
    packet = {"observation/image": camera("agentview_image"), "observation/wrist_image": camera("robot0_eye_in_hand_image"),
              "observation/state": state, "prompt": prompt}
    if set(packet) != POLICY_FIELDS:
        raise ValueError("Policy packet violates the allowed field list")
    return packet
