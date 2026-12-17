"""Run the explicitly authorized v4.2 Dev continuation and publish its terminal event."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from .runtime import OUT, ROOT, configure, read, write
from .stream import hashfile, immutable, stream
from .v42_gpu import GROUPS, METHODS, METHOD_NAMES, SANITY, freeze, v42_progress
from .v41_gate import committed
from .v42_supervise import sample
from .gpu import LAUNCH

RELEASE = OUT/"v42_phase_c_release.json"
RESULT = OUT/"v42_phase_c_result.json"
MODULE = "guard_adapt.v4.v42_phase_c"
NOTE = ("Phase B 的自动判定为 HOLD。主 Dev 每个预算有 80 局，每一局对应 1.25 个百分点。"
        "K=10 的 38/80 并列第一，K=5 的 36/80 落后第一名 2.50 个百分点，超过原上限 0.50 个百分点。"
        "两项预算的 ROHE 均高于 dd_ratio60-dynamic，两组低偏移的求助率和反事实健康误报率均低于 Timely-dynamic。"
        "用户据此明确授权本次三种子开发集评测。终局判据沿用原协议。")


def authorize():
    guard = configure()
    cfg, options = freeze()
    gate = read(OUT/"phase_b_v42_seed0_gate.json")
    assert gate["status"] == "HOLD" and gate["phase_c_released"] is False and not gate["stop_comparators"]
    assert gate["checks"] == dict(rank=False, rohe=True, low_shift=True)
    facts = {}
    for k, count in (("5",36),("10",38)):
        b = gate["by_budget"][k]
        assert all(b[m]["main"]["n"] == 80 for m in METHODS)
        assert b["v4.2"]["main"]["successes"] == count and max(b[m]["main"]["successes"] for m in METHODS) == 38
        assert b["v4.2"]["rohe"] > b["dd_ratio60-dynamic"]["rohe"]
        facts[k] = {m:dict(successes=b[m]["main"]["successes"], n=80, rohe=b[m]["rohe"]) for m in METHODS}
    sanity = gate["sanity"]
    assert all(sanity[g]["v4.2"][key] < sanity[g]["Timely-dynamic"][key]
               for g in SANITY for key in ("call_rate","h_fpr"))
    for g in (*GROUPS,*SANITY):
        for k in ((5,) if g in SANITY else (5,10)):
            committed("v4.2",g,0,k)
    path = OUT/"phase_b_v42_seed0_gate.json"
    assert guard.sealed_hits == gate["sealed_hits"] == 0
    immutable(RELEASE,dict(status="RELEASED_BY_USER", automatic_status="HOLD", phase_c_released=True,
                          note=NOTE, budgets=facts, sanity=sanity, gate_sha256=hashfile(path),
                          phase_b_manifest_sha256=hashfile(OUT/"v42_source_manifest.json"),
                          entry_sha256=hashfile(Path(__file__)), sealed_hits=0))
    return cfg, options


def work():
    guard = configure()
    cfg, options = authorize()
    from . import decision
    if (OUT/"guardadapt_v4_dev_lock.json").exists():
        decision.main(version="v4.2")
        return
    from .b0_gpu import inputs
    from .stream import plans, base_evidence
    # Existing baseline records and the b4 archive prove this part without loading Arm C.
    for group, fold in plans().items():
        if group not in GROUPS:
            continue
        for seed in (1,2):
            stream(None,None,{},[],group,fold,seed,"dd_ratio60-dynamic","dd_ratio60",vs="original",report_progress=v42_progress)
            for k in (5,10):
                c = committed("dd_ratio60-dynamic",group,seed,k)
                assert c["source_sha256"] == hashfile(Path(c["archive_source"]))
                if group == "camera_view311":
                    for method in METHODS[2:]:
                        committed(method,group,seed,k)
    from .gpu import initialize
    initialize()
    model, bridge, legacy, anchors, folds = inputs()

    def run(method, group, seed):
        policy, aci, pv = options["modes"][method]
        stream(model,bridge,cfg if method.startswith("v4.2") else legacy,anchors,group,folds[group],seed,
               method,policy,aci=aci,pv=pv,vs="original",report_progress=v42_progress)
        for k in (5,10):
            committed(method,group,seed,k)

    for group in GROUPS:
        for seed in (1,2):
            run("v4.2",group,seed)
            if group != "camera_view311":
                for method in METHODS[2:]:
                    run(method,group,seed)
        for method in ("v4.2-no-eguard","v4.2-no-pv"):
            run(method,group,0)

    groups = {}
    for g in GROUPS:
        groups[g] = {method:{str(seed):hashfile(OUT/"streams"/method/g/f"seed-{seed}/stream.json")
                             for seed in ((0,) if method in ("v4.2-no-eguard","v4.2-no-pv") else (0,1,2))}
                     for method in (*METHODS,"v4.2-no-eguard","v4.2-no-pv")}
    signed = dict(options,phase_c_release=dict(file=RELEASE.name,sha256=hashfile(RELEASE),note=NOTE))
    immutable(OUT/"v42_matrix.json",dict(configuration=signed,methods=METHOD_NAMES,groups=groups,sealed_hits=guard.sealed_hits))
    from .inventory import main as inventory
    from .ledger_audit import verify
    inventory("v42_inventory.json")
    verify("v42_ledger_audit.json")
    import pytest
    tests=["guard_adapt.v4."+m for m in ("test_v4_invariants","test_fast_eval","test_eguard","test_v42")]
    code=pytest.main(["-q","-p","no:cacheprovider","--import-mode=importlib","--basetemp="+str(OUT/"runtime/pytest42"),
                      "--junitxml="+str(OUT/"v42_invariants.xml"),"--pyargs",*tests])
    if code != pytest.ExitCode.OK:
        raise RuntimeError(f"Invariant suite exited with {code}")
    # Add the release note to the report before decision.main hashes and locks it.
    original_report = decision.mds
    def with_release(metrics):
        body = original_report(metrics).split("\n",1)
        return body[0]+"\n\n"+NOTE+"\n"+body[1]
    try:
        decision.mds = with_release
        decision.main(version="v4.2")
    finally:
        decision.mds = original_report
    assert guard.sealed_hits == 0


def terminal():
    from .decision import main as verify_lock
    verify_lock(version="v4.2")
    lock = read(OUT/"guardadapt_v4_dev_lock.json")
    metrics = read(OUT/"dev_v4_metrics.json")
    resources = metrics["resources"]
    assert metrics["configuration"]["phase_c_release"]["sha256"] == hashfile(RELEASE)
    assert NOTE in (OUT/"DEV_V4_DECISION_REPORT.md").read_text()
    assert metrics["verdict"] == lock["verdict"] and metrics["version"] == "v4.2"
    assert lock["sealed_hits"] == resources["sealed_hits"] == configure().sealed_hits == 0
    assert not resources["temporary_samples"] and resources["minimum_free_bytes"] > 150_000_000_000
    assert lock["tests"]["real_model"]["hidden15_drift"] == 0.
    rates = {}
    for short, method in (("v42","v4.2"),("timely","TimelyDAgger-Fair"),("elapsed","Elapsed-ArmC")):
        for k in ("5","10"):
            rate = metrics["by_budget"][k]["methods"][method]["main"]
            assert rate["n"]==240 and len(rate["by_seed"])==3
            rates[f"K{k}_{short}"]=rate["mean"]
    msg = ", ".join([f"verdict={lock['verdict']}",*(f"{k}={v:.4%}" for k,v in rates.items()),"sealed_hits=0"])
    return dict(status="DONE",verdict=lock["verdict"],rates=rates,message="PHASE_C_DONE: "+msg,
                sealed_hits=0,lock_sha256=hashfile(OUT/"guardadapt_v4_dev_lock.json"))


def supervise():
    from .supervise import busy
    configure()
    with (OUT/"supervisor.lock").open("a+") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if RESULT.exists():
            return
        authorize()
        while busy():
            sample()
            time.sleep(10)
        for attempt in range(1,4):
            sample()
            with (OUT/"v42_phase_c_worker.log").open("a") as log:
                child=subprocess.Popen(["bash",str(LAUNCH),MODULE,"work"],stdout=log,stderr=subprocess.STDOUT)
                while True:
                    try:
                        code=child.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        sample()
            if code==0:
                receipt=terminal()
                break
            print(f"worker exit {code}, attempt {attempt}",flush=True)
            if attempt==3:
                raise RuntimeError("Worker repeatedly exited; see v42_phase_c_worker.log")
            time.sleep(15)
    v42_progress("v42_dev_complete",verdict=receipt["verdict"])
    immutable(RESULT,receipt)


def wait_event():
    """Wait for one atomic terminal file using Linux directory events."""
    configure()
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0:
        raise OSError(ctypes.get_errno(),"inotify_init1")
    try:
        if libc.inotify_add_watch(fd,os.fsencode(OUT),0x80 | 0x100)<0:
            raise OSError(ctypes.get_errno(),"inotify_add_watch")
        while not RESULT.exists():
            os.read(fd,65536)
        print(read(RESULT)["message"],flush=True)
    finally:
        os.close(fd)


if __name__=="__main__":
    os.environ["GUARD_ADAPT_VERSION"]="4.2"
    {"supervise":supervise, "work":work, "wait-event":wait_event}[sys.argv[1]]()
