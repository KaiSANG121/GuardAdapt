"""Control the renderer's process-local RNGs at construction and at every registered reset."""
import hashlib
import json
import random

import numpy as np


def construction_seed(row):
    token = json.dumps([row["suite"],row["name"]], separators=(",",":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)


def install(loader):
    from libero.libero import envs
    build = envs.OffScreenRenderEnv
    receive = loader.receive
    row = env = None

    def checked_receive(stream):
        nonlocal row
        msg = receive(stream)
        if isinstance(msg, dict):
            cmd = str(msg.get("command", ""))
            if cmd == "open":
                row = json.loads(str(msg["row"]))
            elif cmd == "reset":
                seed_all(row["seed"])
                env.seed(row["seed"])
        return msg

    def seeded_build(*args, **kwargs):
        nonlocal env
        seed_all(construction_seed(row))
        env = build(*args, **kwargs)
        return env

    loader.receive = checked_receive
    envs.OffScreenRenderEnv = seeded_build
