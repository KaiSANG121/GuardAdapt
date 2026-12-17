"""Observe repeated RPC resets for the interrupted registered deployment without querying a policy or task outcomes."""
import hashlib

from ..runtime import OUT, digest, gpu_lock, initialize_libraries, read, write


def fingerprint(observation):
    import numpy as np
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k, v in observation.items() if k != "prompt"}


def main():
    gpu_lock()
    initialize_libraries()
    from ..wire import simulator
    from ..wire.compat import validate
    from guard_adapt import env_loader
    validate()
    simulator.configure()
    row = read(OUT / "streams/Elapsed-ArmC/sanity_light_08/seed-0/protocol.json")["roster"][1]
    hashes = []
    with simulator.mode("deploy"):
        for i in range(4):
            if i == 2:
                env_loader._close_idle_workers()
            with env_loader.VisualEnv(row, paired=True) as env:
                hashes.append(fingerprint(env.reset()))
    p = OUT / "s2_interrupted_row_reset_digest.json"
    write(p, dict(source=digest(__file_path()), row=row, reset_only=True, fresh_at=[0, 2],
                  observations=hashes), once=True, readonly=True)
    print([[a[k] == b[k] for k in sorted(a)] for a, b in zip(hashes, hashes[1:])], flush=True)


def __file_path():
    from pathlib import Path
    return Path(__file__)


if __name__ == "__main__":
    main()
