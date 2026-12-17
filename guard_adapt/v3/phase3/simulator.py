"""Bind renderer processes to registered roles. Only deployment can request rescue pairs."""
from contextlib import contextmanager
import json
import os
import subprocess
import sys
from functools import lru_cache

from .phase3_seal import LeakageError, OUT, Phase3Seal, read, sha

@lru_cache(maxsize=1)
def registration():
    raw=(OUT/"phase3_protocol.json").read_bytes()
    receipt=read(OUT/"UNSEAL_RECEIPT.json")
    assert sha(raw)==receipt["protocol_sha256"]
    return Phase3Seal(json.loads(raw))

@contextmanager
def mode(value):
    before=os.environ.get("GUARDADAPT_P3_ROLE")
    os.environ["GUARDADAPT_P3_ROLE"]=value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("GUARDADAPT_P3_ROLE",None)
        else:
            os.environ["GUARDADAPT_P3_ROLE"]=before

def configure():
    from guard_adapt.v3 import sim_v3,seal_v3
    from guard_adapt import env_loader as loader
    if getattr(loader,"_p3_configured",False):
        return
    sim_v3.OUT=seal_v3.OUT=OUT
    sim_v3.configure()
    gate=registration()
    original=loader._metadata
    @lru_cache(maxsize=1)
    def metadata():
        rows=original().copy()
        for row in gate.hold.values():
            if row["perturbation_type"]=="layout":
                rows[row["variant_id"]]={k:v for k,v in row.items() if k not in ("seed","init_index")}
        return rows
    loader._metadata=metadata
    last={}
    render_sources={(r["task"],r["init_index"],r["seed"]) for r in gate.stream.values()}
    def checked(row):
        role=os.environ.get("GUARDADAPT_P3_ROLE")
        if role=="deploy" and row["perturbation_type"]=="clean":
            canonical=loader._clean(row)
            if row!=canonical or (row["task"],row["init_index"],row["seed"]) not in render_sources:
                raise LeakageError("Unregistered clean rescue renderer")
            seal_v3.SealV3.from_disk().assert_open(row["variant_id"],row["init_index"])
        else:
            gate.require(row,role)
            meta=metadata()[row["variant_id"]]
            if any(meta[k]!=v for k,v in row.items() if k not in ("init_index","seed")):
                raise LeakageError("Renderer assignment differs from vendor metadata")
        last["row"]=row
        return row
    loader._checked=checked
    channel=loader._Channel
    class RoleChannel(channel):
        def __init__(self,row,role,paired=False):
            purpose=os.environ["GUARDADAPT_P3_ROLE"]
            if purpose=="evaluate" and (paired or role!="episode"):
                raise LeakageError("Holdout rescue access")
            # An idle worker inherits its role at spawn. Never recycle across roles.
            previous=loader._available
            loader._available=idle.setdefault(purpose,{})
            try:
                super().__init__(row,role,paired)
                self.idle=loader._available
            finally:
                loader._available=previous
        def close(self):
            previous=loader._available
            loader._available=getattr(self,"idle",idle[os.environ["GUARDADAPT_P3_ROLE"]])
            try:
                super().close()
            finally:
                loader._available=previous
    idle={}
    import atexit
    def close():
        for pool in idle.values():
            for stack in pool.values():
                while stack:
                    loader._reap(stack.pop())
    atexit.register(close)
    loader._Channel=RoleChannel
    normal_initial=loader._initial_row
    def initial(path,i):
        row=last["row"]
        if row["perturbation_type"]!="layout":
            return normal_initial(path,i)
        if os.environ["GUARDADAPT_P3_ROLE"]!="evaluate" or i!=0:
            raise LeakageError("Unregistered layout reset")
        from sim_variants import variant_files,load_states
        actual=variant_files("libero_10",row["name"])[2]
        # Published layout archives contain one authored 1-D state.
        states=load_states(actual)
        assert len(states)==1
        return states[0].copy()
    loader._initial_row=initial
    class Worker:
        TimeoutExpired=subprocess.TimeoutExpired
        @staticmethod
        def Popen(args,**kwargs):
            argv=list(args)
            i=argv.index("-m")+1
            assert argv[i]=="guard_adapt.env_loader"
            argv[i]="guard_adapt.v3.phase3.simulator"
            return subprocess.Popen(argv,**kwargs)
    loader.subprocess=Worker
    loader._p3_configured=True

if __name__=="__main__":
    configure()
    from guard_adapt.v3.sim_v3 import serve
    serve()
