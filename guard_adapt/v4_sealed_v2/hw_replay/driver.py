"""Run the frozen Base and adaptive streams under the hardware EGL amendment."""
import fcntl
import json
import os
import subprocess
import sys
import time

from ..registration import LOCK, METHODS, PROTOCOL, RECEIPT
from ..replay.driver import EVENTS, resource_sample
from ..runtime import LAUNCH, OUT, digest, isolate, read, write
from .runtime_patch import GpuBusy, apply, gpu_availability, shared_gpu_lock


def worker():
    apply()
    isolate()
    from .amendment import validate
    from ..seal import registered
    validate()
    gate = registered()
    if (OUT / EVENTS["final"]).exists():
        return
    try:
        admission = shared_gpu_lock()
    except GpuBusy as error:
        print(error, flush=True)
        raise SystemExit(75) from error
    print("worker_gpu_admission", json.dumps(admission), flush=True)
    with (OUT/"hw_supervise.log").open("a") as monitor_log:
        subprocess.Popen(["bash", str(LAUNCH), __package__+".start", "observe", str(os.getppid()), str(os.getpid())],
                         stdin=subprocess.DEVNULL, stdout=monitor_log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    from ..runner import engine
    from . import simulator, observations
    engine.gpu_lock = shared_gpu_lock
    engine.configure, engine.mode = simulator.configure, simulator.mode
    model, bridge, anchors = engine.initialize()
    observations.install()
    from . import streams, reporting
    from .. import report
    from ..wire import tables
    report.tex, report.render, report.metrics = tables.tex, reporting.render, reporting.metrics
    protocol = read(PROTOCOL)
    low = [g for g in protocol["fold_order"] if protocol["folds"][g]["kind"] in ("light", "background")]
    main = [g for g in protocol["fold_order"] if g not in low]

    evaluate = engine.evaluate
    def timed_queue(model, folder, rows):
        start = time.time()
        print("base_queue_start", json.dumps(dict(queue=folder.name, count=len(rows), epoch=start)), flush=True)
        results = evaluate(model, folder, rows)
        print("base_queue_done", json.dumps(dict(queue=folder.name, count=len(results),
                                                  seconds=time.time()-start)), flush=True)
        return results

    engine.evaluate = timed_queue
    try:
        base = engine.base(model, protocol)
    finally:
        engine.evaluate = evaluate
    for seed in (0, 1, 2):
        for group in (low + main if seed == 0 else main):
            for method in METHODS:
                streams.run(model, bridge, anchors, base, protocol, group, seed, method)
        if seed == 0 and not (OUT / EVENTS["interim"]).exists():
            write(OUT / EVENTS["interim"], report.publish([0]), once=True, readonly=True)

    from .audit import final_audit
    final_audit()
    import pytest
    code = pytest.main(["-q", "-p", "no:cacheprovider", "--import-mode=importlib",
                        "--basetemp="+str(OUT/"runtime/pytest"), "--junitxml="+str(OUT/"sealed_v2_invariants.xml"),
                        "--pyargs", __package__+".test_invariants", "guard_adapt.v4_sealed_v2.wire.test_rpc"])
    if code != pytest.ExitCode.OK:
        raise RuntimeError(f"Final invariants failed: {code}")
    done = report.publish([0, 1, 2])
    evidence = [done["metrics"], done["report"], "paper_tables_sealed_v2.tex", "sealed_v2_ledger_audit.json",
                "sealed_v2_invariants.xml", "s2_hw_egl_amendment.json", "s2_hw_reset_determinism_check.json",
                "s2_attempt2_llvmpipe_archive.json", "s2_determinism_amendment.json", "s2_reset_determinism_check.json",
                "s2_attempt1_archive.json", "s2_shadow_pairing_incident.json", "s2_interrupted_row_reset_digest.json",
                "wire_compatibility_receipt.json", "runtime_bindings_receipt.json", "representative.bf16.pkl",
                PROTOCOL.name, RECEIPT.name, EVENTS["interim"], "sealed_v2_seed0_metrics.json", "SEALED_V2_SEED0_INTERIM.md"]
    resource_sample()
    assert gate.sealed_hits == 0
    write(OUT / EVENTS["final"], dict(done, status="SEALED_EVALUATION_COMPLETE", dev_lock_sha256=digest(LOCK),
                                      production_denials=gate.sealed_hits, resources=read(OUT/"resources.json"),
                                      evidence_sha256={f:digest(OUT/f) for f in evidence}), once=True, readonly=True)


def supervise():
    apply()
    isolate()
    with (OUT / "supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / EVENTS["final"]).exists():
            return
        from .amendment import validate
        validate()
        while True:
            while not gpu_availability()["ready"]:
                resource_sample()
                time.sleep(5)
            resource_sample()
            print("starting hardware worker", time.time(), flush=True)
            with (OUT / "worker.log").open("a") as log:
                child = subprocess.Popen(["bash", str(LAUNCH), __package__+".driver", "worker"],
                                         stdout=log, stderr=subprocess.STDOUT)
                try:
                    while True:
                        try:
                            code = child.wait(timeout=20)
                            break
                        except subprocess.TimeoutExpired:
                            resource_sample()
                except BaseException:
                    child.terminate()
                    child.wait()
                    raise
            if code != 75:
                break
            print("Shared GPU admission changed before worker initialization", flush=True)
            time.sleep(5)
        if code or not (OUT / EVENTS["final"]).is_file():
            raise RuntimeError(f"Worker exited with code {code} before committing final evidence")


if __name__ == "__main__":
    {"worker": worker, "supervise": supervise}[sys.argv[1]]()
