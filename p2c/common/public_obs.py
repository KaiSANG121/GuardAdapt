"""Public policy packet used by every decision primitive."""
import numpy as np

FIELDS = frozenset(("observation/image", "observation/wrist_image", "observation/state", "prompt"))


def assert_public_obs(obs):
    if not hasattr(obs, "keys") or set(obs.keys()) != FIELDS:
        raise ValueError("Expected exactly the two RGB views, proprioception and prompt")
    for key in ("observation/image", "observation/wrist_image"):
        img = obs[key]
        if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[-1] != 3:
            raise ValueError(f"Invalid RGB camera {key}")
    state = np.asarray(obs["observation/state"])
    if state.shape != (8,) or not np.issubdtype(state.dtype, np.number) or not np.isfinite(state).all():
        raise ValueError("Expected eight finite proprioception components")
    if not isinstance(obs["prompt"], str):
        raise ValueError("Prompt must be a string")


def finger_width(obs):
    assert_public_obs(obs)
    q = obs["observation/state"]
    return abs(float(q[7] - q[6]))
