"""Compare public reset states exactly and public reset images in native RGB units."""
import hashlib
import io
import json

import numpy as np

from ..runtime import OUT, digest, read, write
from ..replay.check import fingerprints
from ..replay.observations import PolicyTrace

RGB = ("observation/image", "observation/wrist_image")
STATE = "observation/state"
MAX_RESET_RGB_ERROR = 5


def fail(detail):
    write(OUT / "s2_replay_integrity_stop.json", detail, once=True, readonly=True)
    raise RuntimeError("Hardware replay reset integrity check failed: " + detail["reason"])


def compare_reset(row, obs):
    key = [row["variant_id"], row["init_index"], row["seed"]]
    name = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
    folder = OUT / "reset_fingerprints"
    path = folder / (name + ".json")
    rgb_name = "rgb/" + name + ".npz"
    rgb_path = folder / rgb_name
    hashes = fingerprints(obs)
    images = {k: np.asarray(obs[k]) for k in RGB}
    if not path.is_file():
        if any(v.dtype != np.uint8 for v in images.values()):
            fail(dict(reason="unexpected RGB dtype", identity=key))
        buf = io.BytesIO()
        np.savez_compressed(buf, **images)
        # A crash before the manifest leaves an uncommitted sidecar; retry may replace it.
        write(rgb_path, buf.getvalue())
        write(path, dict(identity=key, observations=hashes, rgb_reference=dict(path=rgb_name, sha256=digest(rgb_path))),
              once=True)
        return
    baseline = read(path)
    if baseline["identity"] != key or baseline["observations"][STATE] != hashes[STATE]:
        fail(dict(reason="reset physics state mismatch", identity=key, expected=baseline, actual=hashes))
    mismatches = [k for k in RGB if baseline["observations"][k] != hashes[k]]
    if not mismatches:
        return
    if digest(rgb_path) != baseline["rgb_reference"]["sha256"]:
        fail(dict(reason="corrupt reference RGB", identity=key))
    differences = {}
    with np.load(rgb_path, allow_pickle=False) as saved:
        for k in mismatches:
            before, after = saved[k], images[k]
            if before.shape != after.shape or before.dtype != after.dtype or after.dtype != np.uint8:
                fail(dict(reason="reset image layout changed", identity=key, field=k))
            error = np.abs(before.astype(np.int16) - after.astype(np.int16))
            differences[k] = dict(max_abs=int(error.max()), mean_abs=float(error.mean()),
                                  changed_channels=int(np.count_nonzero(error)),
                                  changed_pixels=int(np.count_nonzero(np.any(error, axis=-1))))
    detail = dict(identity=key, expected=baseline["observations"], actual=hashes, differences=differences)
    if any(d["max_abs"] > MAX_RESET_RGB_ERROR for d in differences.values()):
        fail(dict(reason="macroscopic reset RGB difference", **detail))
    # Preserve each distinct variant without growing indefinitely when the same hashes recur.
    variant = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    write(folder / "rounding" / name / (variant + ".json"), detail, once=True)


def install():
    from guard_adapt import env_loader
    if getattr(env_loader.VisualEnv.reset, "_hw_integrity", False):
        return
    previous = env_loader.VisualEnv.reset

    def reset(env):
        obs = previous(env)
        compare_reset(env.row, obs)
        return obs

    reset._hw_integrity = True
    env_loader.VisualEnv.reset = reset
