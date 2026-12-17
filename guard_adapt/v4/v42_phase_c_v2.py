"""Evaluate the complete Dev main matrix before spending on the remaining ablations."""
import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from . import decision_v42 as decision
from .runtime import OUT, ROOT, configure, read
from .gpu import LAUNCH
from .stream import stream, immutable, hashfile
from .v42_gpu import GROUPS, METHODS, METHOD_NAMES, v42_progress
from .v41_gate import committed
from .v42_phase_c import NOTE, RELEASE, authorize
from .v42_supervise import sample

RESULT=OUT/"v42_phase_c_v2_result.json"
PROTOCOL=OUT/"v42_phase_c_v2_protocol.json"
WORKER="guard_adapt.v4.v42_phase_c_v2_runtime"


def protocol():
    configure()
    cfg,options=authorize()
    sources={name:hashfile(ROOT/"guard_adapt/v4"/name) for name in
             ("decision_v42.py","v42_phase_c_v2.py","v42_phase_c_v2_runtime.py","test_decision_v42.py")}
    if PROTOCOL.exists():
        saved=read(PROTOCOL)
        assert sources==saved["sources"] and hashfile(RELEASE)==saved["phase_b_release_sha256"]
        return cfg, options
    seen=[(g,s) for g in GROUPS for s in (0,1,2) if (OUT/"streams"/"v4.2"/g/f"seed-{s}"/"stream.json").exists()]
    assert len(seen)==7
    budgets={str(k):{m:sum(decision.cell(m,g,s,k)["cohorts"]["main"]["sr"]*20 for g,s in seen)
                     for m in decision.MEMBERS} for k in (5,10)}
    for row in budgets.values():
        for method,count in row.items():
            assert int(count)==count
            row[method]=int(count)
    immutable(PROTOCOL,dict(sources=sources,phase_b_release_sha256=hashfile(RELEASE),
         observed_before_amendment=dict(cells=[[g,s] for g,s in seen],episodes=len(seen)*20,successes=budgets,
                                        known_ablations=["camera_view311/seed-0"]),
         rank_gate="Both budgets strictly highest OOD successes on the full 240 paired Dev episodes, including Base.",
         changes=["Per-group rates <=.15 and strictly below Timely; retain each exact test; require both pooled exact p<.05.",
                  "Replace OOD ROHE >= Timely with strictly greater OOD net gains; retain the exact test vs v3.1.",
                  "Run remaining main streams before pending ablations. Retain all historical data and thresholds."],
         seal="Dev only",phase_b_note=NOTE))
    return cfg,options


def work():
    from .gpu import initialize
    initialize()
    guard=configure()
    cfg,options=protocol()
    if (OUT/"guardadapt_v4_dev_lock.json").exists():
        decision.main()
        return
    from .b0_gpu import inputs
    model,bridge,legacy,anchors,folds=inputs()
    def run(method,g,s):
        folder=OUT/"streams"/method/g/f"seed-{s}"
        if not (folder/"stream.json").is_file() or any(folder.glob("samples-*.pkl.gz")):
            policy,aci,pv=options["modes"][method]
            stream(model,bridge,cfg if method.startswith("v4.2") else legacy,anchors,g,folds[g],s,method,policy,
                   aci=aci,pv=pv,vs="original",report_progress=v42_progress)
        for k in (5,10):
            committed(method,g,s,k)
    for g in GROUPS:
        for s in (1,2):
            for method in (METHODS[0],*METHODS[2:]):
                run(method,g,s)
    gate=decision.main_gate()
    if gate["status"]!="PASS":
        return
    for g in GROUPS:
        for method in ("v4.2-no-eguard","v4.2-no-pv"):
            run(method,g,0)
    groups={g:{m:{str(s):hashfile(OUT/"streams"/m/g/f"seed-{s}/stream.json")
                  for s in ((0,) if m.startswith("v4.2-no-") else (0,1,2))}
               for m in (*METHODS,"v4.2-no-eguard","v4.2-no-pv")} for g in GROUPS}
    signed=dict(options,phase_c_release=dict(file=RELEASE.name,sha256=hashfile(RELEASE),note=NOTE),
                phase_c_amendment=dict(file=PROTOCOL.name,sha256=hashfile(PROTOCOL)),
                main_gate_sha256=hashfile(decision.GATE))
    immutable(OUT/"v42_matrix.json",dict(configuration=signed,methods=METHOD_NAMES,groups=groups,sealed_hits=guard.sealed_hits))
    from .inventory import main as inventory
    from .ledger_audit import verify
    inventory("v42_inventory.json")
    verify("v42_ledger_audit.json")
    import pytest
    # Frozen v4 modules and the added adjudicator are the full v4 test suite.
    tests=sorted((ROOT/"guard_adapt/v4").glob("test_*.py"))
    code=pytest.main(["-q","-p","no:cacheprovider","--import-mode=importlib","--basetemp="+str(OUT/"runtime/pytest42"),
                      "--junitxml="+str(OUT/"v42_invariants.xml"),"--pyargs",
                      *["guard_adapt.v4."+p.stem for p in tests]])
    if code!=pytest.ExitCode.OK:
        raise RuntimeError(f"Invariant suite exited with {code}")
    decision.main(version="v4.2")
    assert guard.sealed_hits==0


def terminal():
    from .runtime import disk
    gate=read(decision.GATE)
    assert gate["sealed_hits"]==configure().sealed_hits==0 and disk()>150_000_000_000
    assert not any(OUT.rglob("samples-*.pkl.gz")) and not any(OUT.rglob(".samples-*.pkl.gz.*.tmp"))
    rates={}
    for label,m in (("v42","v4.2"),("timely","TimelyDAgger-Fair"),("elapsed","Elapsed-ArmC")):
        for k in ("5","10"):
            rates[f"K{k}_{label}"]=gate["by_budget"][k][m]["main"]["mean"]
    formatted=", ".join(f"{k}={v:.4%}" for k,v in rates.items())
    event=dict(rates=rates,sealed_hits=0,main_gate_sha256=hashfile(decision.GATE))
    if gate["status"]!="PASS":
        assert not (OUT/"guardadapt_v4_dev_lock.json").exists()
        return dict(event,status="NEED_V43",message="STAGE_C1_NEED_V43: "+formatted)
    decision.main()
    lock=read(OUT/"guardadapt_v4_dev_lock.json")
    metrics=read(OUT/"dev_v4_metrics.json")
    assert metrics["verdict"]==lock["verdict"] and lock["sealed_hits"]==0
    assert metrics["checks"]["hidden15_drift_zero"] and metrics["checks"]["full_pytest_pass"]
    assert metrics["configuration"]["phase_c_amendment"]["sha256"]==hashfile(PROTOCOL)
    assert all(lock["sources"]["guard_adapt/v4/"+n]==h for n,h in read(PROTOCOL)["sources"].items())
    assert NOTE in (OUT/"DEV_V4_DECISION_REPORT.md").read_text()
    return dict(event,status="DONE",verdict=lock["verdict"],lock_status=lock["status"],
                lock_sha256=hashfile(OUT/"guardadapt_v4_dev_lock.json"),
                message=f"PHASE_C_DONE: verdict={lock['verdict']}, lock_status={lock['status']}, "+formatted+", sealed_hits=0")


def supervise():
    from .supervise import busy
    configure()
    with (OUT/"supervisor.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RESULT.exists():
            return
        protocol()
        for attempt in range(1,4):
            while busy():
                sample()
                time.sleep(10)
            with (OUT/"v42_phase_c_v2_worker.log").open("a") as log:
                worker=subprocess.Popen(["bash",str(LAUNCH),WORKER,"work"],stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:
                        code=worker.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        sample()
            if code==0:
                receipt=terminal()
                break
            print(f"worker exit {code}, attempt {attempt}",flush=True)
            if attempt==3:
                raise RuntimeError("Worker requires diagnosis; see v42_phase_c_v2_worker.log")
            time.sleep(15)
    v42_progress("phase_c_v2_finished",status=receipt["status"])
    immutable(RESULT,receipt)


def wait_event():
    configure()
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0:
        raise OSError(ctypes.get_errno(),"inotify_init1")
    try:
        if libc.inotify_add_watch(fd,os.fsencode(OUT),0x80|0x100)<0:
            raise OSError(ctypes.get_errno(),"inotify_add_watch")
        while not RESULT.exists():
            os.read(fd,65536)
        print(read(RESULT)["message"],flush=True)
    finally:
        os.close(fd)
