"""Continuous, locked wrist directions in the public (rotated OpenPI) image."""
import numpy as np
from scipy.spatial.transform import Rotation
from .public_obs import assert_public_obs

# Native MuJoCo OpenGL is bottom-up. OpenPI flips both image dimensions.
# Public image right is -camera-X, public image up is +camera-Y.
CAM_AXES = dict(UP=(0,1,0), DOWN=(0,-1,0), LEFT=(1,0,0),
                RIGHT=(-1,0,0), FORWARD=(0,0,-1), BACKWARD=(0,0,1))


def wrist_directions(obs, camera_to_eef):
    assert_public_obs(obs)
    fixed = np.asarray(camera_to_eef, dtype=float)
    if fixed.shape != (3,3) or not np.allclose(fixed.T @ fixed, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(fixed), 1):
        raise ValueError("Expected a proper rigid camera rotation")
    rot = Rotation.from_rotvec(obs["observation/state"][3:6]).as_matrix() @ fixed
    return {name: rot @ axis for name, axis in CAM_AXES.items()}
