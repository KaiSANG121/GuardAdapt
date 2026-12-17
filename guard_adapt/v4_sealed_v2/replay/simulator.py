"""Authenticate both ends of every renderer open RPC and keep warm workers role-specific."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
import subprocess
import sys
from ..runtime import OUT,ROOT,LAUNCH,isolate
from ..seal import registered

ROLE="GUARDADAPT_S2_ROLE"
_last=None
_channel=ContextVar("s2_channel",default=None)


@contextmanager
def mode(purpose):
    global _last
    if purpose not in ("deploy","evaluate"):raise ValueError(purpose)
    from guard_adapt import env_loader as loader
    if _last!=purpose:
        loader._close_idle_workers()
        _last=purpose
    before=os.environ.get(ROLE)
    os.environ[ROLE]=purpose
    try:yield
    finally:
        if before is None:os.environ.pop(ROLE,None)
        else:os.environ[ROLE]=before


def configure(worker_role=None):
    isolate()
    gate=registered()
    from guard_adapt import env_loader as loader
    if getattr(loader,"_s2_configured",False):return
    loader.OUT=OUT
    role=lambda:os.environ.get(ROLE)
    def checked(row):
        channel=_channel.get() or worker_role or "episode"
        gate.require(row,role(),channel)
        meta=loader._metadata()[row["variant_id"]]
        if any(meta.get(k)!=v for k,v in row.items() if k not in ("init_index","seed")):
            gate.deny("Vendor metadata disagrees with registered row")
        return row
    loader._checked=checked
    original=loader._Channel
    class Channel(original):
        def __init__(self,row,channel,paired=False):
            gate.require(row,role(),channel,paired)
            token=_channel.set(channel)
            try:super().__init__(row,channel,paired)
            finally:_channel.reset(token)
    loader._Channel=Channel
    receive=loader.receive
    def authorized_receive(stream):
        msg=receive(stream)
        if isinstance(msg,dict) and msg.get("command")=="open":
            gate.require(json.loads(str(msg["row"])),role(),worker_role,bool(msg["paired"]))
        return msg
    if worker_role:loader.receive=authorized_receive
    class Worker:
        TimeoutExpired=subprocess.TimeoutExpired
        @staticmethod
        def Popen(args,**kwargs):
            i=args.index("-m")
            assert args[i+1]=="guard_adapt.env_loader" and role() in ("deploy","evaluate")
            kwargs["env"]["PYTHONHASHSEED"]="0"
            kwargs["env"]["GUARDADAPT_S2_SIM_PATH"]=kwargs["env"]["PYTHONPATH"]
            return subprocess.Popen(["bash",str(LAUNCH),"guard_adapt.v4_sealed_v2.replay.simulator",*args[i+2:]],**kwargs)
    loader.subprocess=Worker
    endpoint=loader._socket_endpoint
    @contextmanager
    def bounded():
        with endpoint() as (local,remote):
            local.settimeout(150)
            yield local,remote
    loader._socket_endpoint=bounded
    loader._s2_configured=True


def worker():
    private=os.environ["GUARDADAPT_S2_SIM_PATH"]
    os.environ["PYTHONPATH"]=private
    sys.path[:0]=[*private.split(os.pathsep),str(ROOT/"libero_probe/sim_env/lib/python3.11/site-packages")]
    assert sys.argv[2] in ("episode","renderer")
    os.chdir(os.environ["TMPDIR"])
    configure(sys.argv[2])
    from guard_adapt import env_loader
    from .rng import install
    from . import raster
    raster.install()
    install(env_loader)
    env_loader._serve(int(sys.argv[1]),sys.argv[2])


if __name__=="__main__":worker()
