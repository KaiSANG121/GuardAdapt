"""Gate A offline development episode entry points."""
from __future__ import annotations

import numpy as np


def init_public(row):
    from p2c.gates.build_splits_v2 import assert_dev_episode
    from p2c.common.public_obs import assert_public_obs
    from rollout import init_env
    from sim_variants import public_observation
    assert_dev_episode(row)
    env, prompt, raw = init_env(row)
    try:
        packet = public_observation(raw, prompt)
        assert_public_obs(packet)
    except BaseException:
        env.close()
        raise
    env.p2c_dev_identity = (row["variant_id"], int(row["init_index"]), int(row["seed"]))
    return env, packet


def step_public(env, action):
    from p2c.common.public_obs import assert_public_obs
    from sim_variants import public_observation
    action = np.asarray(action)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Expected finite 7-D action")
    raw = env.step(action.tolist())[0]
    packet = public_observation(raw, env.language_instruction)
    assert_public_obs(packet)
    return packet
