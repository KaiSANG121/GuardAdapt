"""A private socket between the simulator and frozen policy. No simulator objects cross it."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import socket
import struct
import subprocess
import sys

import numpy as np


PUBLIC = frozenset(("observation/image", "observation/wrist_image", "observation/state", "prompt"))
ROOT = Path(__file__).resolve().parent


def send(stream, fields):
    buf = BytesIO()
    np.savez(buf, **fields)
    packet = buf.getvalue()
    stream.write(struct.pack("!I", len(packet)))
    stream.write(packet)
    stream.flush()


def receive(stream):
    length = stream.read(4)
    if not length:
        return None
    size, = struct.unpack("!I", length)
    if size > 4 * 1024 * 1024:
        raise ValueError("Oversized observation packet")
    raw = stream.read(size)
    if len(raw) != size:
        raise EOFError("Incomplete policy packet")
    with np.load(BytesIO(raw), allow_pickle=False) as fields:
        return {k: fields[k] for k in fields.files}


class ProcessChannel:
    def __init__(self, command):
        parent, child = socket.socketpair()
        self.socket = parent
        self.stream = parent.makefile("rwb")
        try:
            self.process = subprocess.Popen(command(child.fileno()), pass_fds=(child.fileno(),))
        finally:
            child.close()
        result = receive(self.stream)
        if result is None or str(result["status"]) != "ready":
            raise RuntimeError("Policy process did not finish initialization")

    def close(self):
        self.stream.close()
        self.socket.close()
        self.process.wait()


class LocalPolicy(ProcessChannel):
    def __init__(self, checkpoint, *, features):
        super().__init__(lambda fd: [str(ROOT/"policy_python.sh"), str(ROOT/"transport.py"), str(fd),
                                     str(checkpoint), "features" if features else "native"])

    def sample(self, obs, noise):
        if set(obs) != PUBLIC:
            raise ValueError("Simulator attempted to send fields outside the OpenPI observation contract")
        send(self.stream, dict(obs, noise=noise))
        result = receive(self.stream)
        if result is None:
            raise RuntimeError(f"Policy worker stopped (pid {self.process.pid})")
        if result["actions"].shape != (10,7) or not np.isfinite(result["actions"]).all():
            raise ValueError("Invalid policy action chunk")
        return result



def serve(fd, checkpoint, mode):
    from policy_worker import Pi05InstrumentedPolicy, validate_obs

    policy = Pi05InstrumentedPolicy.from_checkpoint(checkpoint)
    with socket.socket(fileno=fd) as sock, sock.makefile("rwb") as stream:
        send(stream, {"status": "ready"})
        while (record := receive(stream)) is not None:
            if set(record) != PUBLIC | {"noise"}:
                raise ValueError("Unexpected input fields at policy boundary")
            noise = record.pop("noise")
            if noise.dtype != np.float32 or noise.shape != (10,32) or not np.isfinite(noise).all():
                raise ValueError("Invalid initial noise")
            record["prompt"] = record["prompt"].item()
            validate_obs(record)
            if mode == "native":
                response = {"actions": policy.infer_native(record, noise=noise)["actions"]}
            elif mode == "features":
                trial = policy.encode_prefix_and_sample(record, noise=noise)
                mid, minus4 = trial["z_mid_mean"]
                response = {k:trial[k] for k in ("actions","z_mean","z_last")}
                response.update(z_mid_mean=mid, z_minus4_mean=minus4)
            else:
                raise ValueError(mode)
            send(stream, response)


if __name__ == "__main__":
    serve(int(sys.argv[1]), sys.argv[2], sys.argv[3])
