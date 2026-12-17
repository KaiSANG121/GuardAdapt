"""Durable render identity checks; policy code only receives its registered public observations."""
import hashlib
import json

from ..runtime import OUT, read, write
from .check import fingerprints


def fail(detail):
    write(OUT/"s2_replay_integrity_stop.json",detail,once=True,readonly=True)
    raise RuntimeError("Counterfactual or reset identity failure; evidence preserved")


def install():
    from guard_adapt import env_loader
    previous = env_loader.VisualEnv.reset

    def reset(env):
        obs = previous(env)
        row = env.row
        key = [row["variant_id"],row["init_index"],row["seed"]]
        name = hashlib.sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()
        path = OUT/"reset_fingerprints"/(name+".json")
        observed = dict(identity=key,observations=fingerprints(obs))
        if path.is_file() and read(path)!=observed:
            fail(dict(reason="reset mismatch",expected=read(path),actual=observed))
        write(path,observed,once=True)
        return obs

    env_loader.VisualEnv.reset = reset


class PolicyTrace:
    def __init__(self, model):
        self.model=model
        self.frames=[]

    def __getattr__(self,key):
        return getattr(self.model,key)

    def predict(self, obs, *args, **kwargs):
        import numpy as np
        actions, z=self.model.predict(obs,*args,**kwargs)
        h=fingerprints(obs)
        h["actions"]=hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
        self.frames.append(h)
        return actions,z
