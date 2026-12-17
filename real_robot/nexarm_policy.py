"""NexArm 6-DoF LeRobot v2.1 policy transforms and pi0.5 dense inference config."""
from __future__ import annotations

import dataclasses
import pathlib
from typing import Sequence

import einops
import numpy as np
from typing_extensions import override

from openpi import transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import optimizer as _optimizer


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class NexArmInputs(transforms.DataTransformFn):
    """Map NexArm dual-camera (front + wrist) and 6-DoF state/actions into pi0.5 inputs."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": np.asarray(data["observation/state"], dtype=np.float32),
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = np.array(data["actions"], dtype=np.float32, copy=True)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class NexArmOutputs(transforms.DataTransformFn):
    """Slice first 6 dimensions (5 arm joints + 1 gripper) from 32-dim model output."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :6])}


@dataclasses.dataclass(frozen=True)
class LeRobotNexArmDataConfig(_config.DataConfigFactory):
    """DataConfigFactory for 6-DoF NexArm LeRobot v2.1 datasets."""

    use_delta_joint_actions: bool = True
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> _config.DataConfig:
        repack_transform = transforms.Group(
            inputs=[
                transforms.RepackTransform(
                    {
                        "observation/image": "observation.images.front",
                        "observation/wrist_image": "observation.images.wrist",
                        "observation/state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = transforms.Group(
            inputs=[NexArmInputs(model_type=model_config.model_type)],
            outputs=[NexArmOutputs()],
        )

        if self.use_delta_joint_actions:
            delta_action_mask = transforms.make_bool_mask(5, -1)
            data_transforms = data_transforms.push(
                inputs=[transforms.DeltaActions(delta_action_mask)],
                outputs=[transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = _config.ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def build_nexarm_infer_config(
    exp_name: str = "run1_final",
    pytorch_compile_mode: str | None = None,
) -> _config.TrainConfig:
    """Dense (merged LoRA) TrainConfig for PyTorch inference and online GuardAdapt."""
    model = pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=20,
        discrete_state_input=True,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        pytorch_compile_mode=pytorch_compile_mode,
    )
    return _config.TrainConfig(
        name="pi05_nexarm_drawer",
        exp_name=exp_name,
        model=model,
        data=LeRobotNexArmDataConfig(
            repo_id="local/nexarm_drawer_50_v21",
            base_config=_config.DataConfig(prompt_from_task=True),
        ),
        assets_base_dir="/home/kaisang/GuardAdapt/checkpoints/pi05_nexarm_drawer_run1_final/assets",
        checkpoint_base_dir="/home/kaisang/GuardAdapt/checkpoints",
        lr_schedule=_optimizer.CosineDecaySchedule(),
        optimizer=_optimizer.AdamW(),
    )
