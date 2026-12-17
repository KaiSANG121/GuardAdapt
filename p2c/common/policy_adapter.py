"""The frozen PyTorch policy sees only validated public packets via a private socket."""
from __future__ import annotations

import copy
import fcntl
import os
from pathlib import Path
import socket
import sys

import numpy as np

from transport import ProcessChannel, receive, send

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "outputs/libero_m0_m1_probe/assets/pi05_libero_pytorch"
RUNTIME = ROOT / "outputs/p2c_gate_a/runtime/policy"


def _receive(stream):
    reply = receive(stream)
    if reply is None:
        raise RuntimeError("Frozen policy worker disconnected")
    return reply


class FrozenPolicy(ProcessChannel):
    def __init__(self, seed=0):
        super().__init__(lambda fd: [str(ROOT / "p2c/policy_python"), "-m",
                                     "p2c.common.policy_adapter", str(fd)])
        self.reset_noise(seed)

    def reset_noise(self, seed):
        self.rng = np.random.default_rng(seed)

    def sample(self, obs, noise=None, prompt=None):
        from p2c.common.public_obs import assert_public_obs
        assert_public_obs(obs)
        packet = dict(obs)
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError("Expected a string prompt override")
        if noise is None:
            noise = self.rng.standard_normal((10, 32), dtype=np.float32)
        noise = np.asarray(noise)
        if noise.shape != (10, 32) or noise.dtype != np.float32 or not np.isfinite(noise).all():
            raise ValueError("Invalid pi05_libero diffusion noise")
        send(self.stream, dict(packet, request="sample", noise=noise,
                               task_prompt=packet["prompt"] if prompt is None else prompt))
        result = _receive(self.stream)
        if result["actions"].shape != (10, 7) or not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("Invalid action or feature tensor")
        return result

    def get_rng_state(self):
        send(self.stream, {"request": "get_rng"})
        return {"sampler": copy.deepcopy(self.rng.bit_generator.state), "torch": _receive(self.stream)}

    def set_rng_state(self, state):
        send(self.stream, dict(state["torch"], request="set_rng"))
        if str(_receive(self.stream)["status"]) != "restored":
            raise RuntimeError("Torch RNG restore failed")
        self.rng.bit_generator.state = copy.deepcopy(state["sampler"])


def _load():
    import dataclasses
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config
    from policy_worker import Pi05InstrumentedPolicy
    # The upstream factory takes a writable load lock in the read-only M0 tree.
    # Keep the same eager model initialization and put the cross-worker lock under Gate A.
    cfg = get_config("pi05_libero")
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / "load.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        policy = Pi05InstrumentedPolicy(create_trained_policy(cfg, CHECKPOINT, pytorch_device="cuda"))
    if any(p.requires_grad for p in policy.model.parameters()):
        raise RuntimeError("Policy has trainable parameters")
    return policy


def serve(fd):
    import torch
    from policy_worker import validate_obs
    policy = _load()
    with socket.socket(fileno=fd) as sock, sock.makefile("rwb") as stream:
        send(stream, {"status": "ready"})
        while (packet := receive(stream)) is not None:
            request = str(packet.pop("request"))
            if request == "get_rng":
                send(stream, {"cpu": torch.get_rng_state().numpy(),
                              "cuda": torch.cuda.get_rng_state(policy.device).numpy()})
            elif request == "set_rng":
                torch.set_rng_state(torch.from_numpy(packet["cpu"]))
                torch.cuda.set_rng_state(torch.from_numpy(packet["cuda"]), device=policy.device)
                send(stream, {"status": "restored"})
            elif request == "sample":
                task_prompt = str(packet.pop("task_prompt"))
                noise = packet.pop("noise")
                packet["prompt"] = str(packet["prompt"])
                validate_obs(packet)
                # Blank is an explicit language ablation in Full P. Keep the public packet
                # checked against the genuine episode instruction, and substitute only the
                # text passed into the tokenizer, including the zero-length string.
                original = policy.native._input_transform
                try:
                    if task_prompt != packet["prompt"]:
                        policy.native._input_transform = lambda data: original(dict(data, prompt=task_prompt))
                    trial = policy.encode_prefix_and_sample(packet, noise=noise)
                finally:
                    policy.native._input_transform = original
                mid, minus4 = trial["z_mid_mean"]
                send(stream, dict(actions=trial["actions"], z_mean=trial["z_mean"],
                                  z_last=trial["z_last"], z_mid_mean=mid, z_minus4_mean=minus4))
            else:
                raise ValueError(f"Unknown request {request}")


if __name__ == "__main__":
    serve(int(sys.argv[1]))
