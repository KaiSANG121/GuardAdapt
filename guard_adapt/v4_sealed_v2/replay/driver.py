"""Exclusive GPU worker, two immutable milestone events and restartable public reports."""
import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from ..runtime import OUT,CODE,DEV,LAUNCH,LIMIT,digest,free,read,write,used_bytes,initialize_libraries,isolate
from ..registration import METHODS,PROTOCOL,RECEIPT,LOCK,verify_lock

EVENTS={"interim":"sealed_v2_seed0_event.json","final":"sealed_v2_final_lock.json"}


def resource_sample():
    with (OUT/"resources.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _sample()


def _sample():
    p=OUT/"resources.json"
    prior=read(p) if p.exists() else {}
    f=free();n=used_bytes()
    if n>=LIMIT:raise RuntimeError("Sealed-v2 storage budget exhausted")
    write(p,dict(minimum_free_bytes=min(f,prior.get("minimum_free_bytes",f)),peak_bytes=max(n,prior.get("peak_bytes",0)),
                 current_free_bytes=f,footprint=n,epoch=time.time()))


def worker():
    isolate()
    from .amendment import validate
    validate()
    from ..seal import registered
    gate=registered()
    p=read(PROTOCOL)
    assert verify_lock()==p["hashes"]
    for n,h in p["implementation"].items():assert digest(CODE/n)==h,n
    if (OUT/EVENTS["final"]).exists():return
    from . import simulator, observations, raster
    raster.configure()
    from ..runner import engine
    engine.configure,engine.mode=simulator.configure,simulator.mode
    model,bridge,anchors=engine.initialize()
    observations.install()
    from . import streams, reporting
    from ..wire import tables
    streams.mode=simulator.mode
    run=streams.run
    base_rows=engine.base(model,p)
    from .. import report
    report.tex=tables.tex
    report.render=reporting.render
    report.metrics=reporting.metrics
    low=[g for g in p["fold_order"] if p["folds"][g]["kind"] in ("background","light")]
    main=[g for g in p["fold_order"] if g not in low]
    from ..report import publish
    for s in (0,1,2):
        for g in (low+main if s==0 else main):
            for m in METHODS:
                run(model,bridge,anchors,base_rows,p,g,s,m)
        if s==0 and not (OUT/EVENTS["interim"]).exists():
            write(OUT/EVENTS["interim"],publish([0]),once=True,readonly=True)
    from ..runner.audit import final_audit
    final_audit()
    import pytest
    code=pytest.main(["-q","-p","no:cacheprovider","--import-mode=importlib","--basetemp="+str(OUT/"runtime/pytest"),
                      "--junitxml="+str(OUT/"sealed_v2_invariants.xml"),"--pyargs","guard_adapt.v4_sealed_v2.runner.test_invariants","guard_adapt.v4_sealed_v2.wire.test_rpc","guard_adapt.v4_sealed_v2.replay.test_replay"])
    if code!=pytest.ExitCode.OK:raise RuntimeError(f"Invariants failed: {code}")
    done=publish([0,1,2])
    evidence=[done["metrics"],done["report"],"paper_tables_sealed_v2.tex","sealed_v2_ledger_audit.json","sealed_v2_invariants.xml",
              "s2_determinism_amendment.json","s2_reset_determinism_check.json","s2_attempt1_archive.json","s2_shadow_pairing_incident.json","s2_interrupted_row_reset_digest.json","wire_compatibility_receipt.json","runtime_bindings_receipt.json","representative.bf16.pkl",PROTOCOL.name,RECEIPT.name,EVENTS["interim"],"sealed_v2_seed0_metrics.json","SEALED_V2_SEED0_INTERIM.md"]
    resource_sample()
    assert gate.sealed_hits==0
    write(OUT/EVENTS["final"],dict(done,status="SEALED_EVALUATION_COMPLETE",dev_lock_sha256=digest(LOCK),production_denials=0,
                                   evidence_sha256={n:digest(OUT/n) for n in evidence},resources=read(OUT/"resources.json")),once=True,readonly=True)


def supervise():
    isolate()
    with (OUT/"supervisor.lock").open("a+") as ctl:
        fcntl.flock(ctl,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/EVENTS["final"]).is_file():return
        while subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True).strip():
            resource_sample();time.sleep(15)
        resource_sample()
        with (OUT/"worker.log").open("a") as log:
            child=subprocess.Popen(["bash",str(LAUNCH),"guard_adapt.v4_sealed_v2.replay.driver","worker"],stdout=log,stderr=subprocess.STDOUT)
            try:
                while True:
                    try:code=child.wait(timeout=20);break
                    except subprocess.TimeoutExpired:resource_sample()
            except BaseException:
                child.terminate();child.wait();raise
        if code==0 and (OUT/EVENTS["final"]).is_file():return
        raise RuntimeError("Worker stopped; preserve evidence and diagnose before resuming")


def listen(which):
    isolate()
    target=OUT/EVENTS[which]
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0:raise OSError(ctypes.get_errno(),"inotify_init1")
    try:
        if libc.inotify_add_watch(fd,os.fsencode(OUT),0x80|0x100)<0:raise OSError(ctypes.get_errno(),"inotify_add_watch")
        while not target.exists():os.read(fd,65536)
        print(read(target)["message"],flush=True)
    finally:os.close(fd)


if __name__=="__main__":
    if sys.argv[1]=="listen":listen(sys.argv[2])
    else:{"worker":worker,"supervise":supervise}[sys.argv[1]]()
