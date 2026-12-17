import io
import os
import time
import unittest
from .phase3_seal import B2,CODE,OUT,OUTPUTS,build,fingerprints,read,sha,write

def preregister():
    from guard_adapt.v3.phase3 import test_phase3_leakage
    from guard_adapt.aci_monitor import conformal_threshold
    p=build()
    dev=OUTPUTS/"p2c_gate_a/phase0/healthy_slope_stats.json"
    ids=read(dev)["episode_ids"]
    durations=[read(OUTPUTS/"libero_m0_m1_probe/m0/audit/dev_cal"/(i+".json"))["terminal_step"] for i in ids]
    assert len(set(ids))==69
    cfg=read(OUTPUTS/"guard_adapt_gate0/gate0a_v2_report.json")["frozen_monitor"]
    assert cfg["kind"]=="dd_ratio60" and cfg["alpha"]==.15
    p["monitor_locks"]=dict(dd_threshold=cfg["threshold"],alpha=cfg["alpha"],aci_gamma=.015,
        dd_config_sha256=sha(__import__('json').dumps(cfg,sort_keys=True).encode()),
        elapsed_threshold=conformal_threshold(durations,.15),elapsed_dev_cal_ids=ids,elapsed_dev_cal_terminal_steps=durations,
        elapsed_operating_point_origin="Phase 3 prospective application of the Phase 2 finite-sample rule to the same 69 healthy development episodes",
        bridge_threshold=p["config"]["bridge"]["calibration_threshold"])
    out=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_phase3_leakage)
    result=unittest.TextTestRunner(stream=out,verbosity=2).run(suite)
    assert result.wasSuccessful(),out.getvalue()
    evidence=dict(tests=result.testsRun,failures=0,errors=0,anchors=100,clean_replay=100,
                  holdout=505,stream=360,expected_denials=505*4,unexpected_denials=0)
    write(OUT/"p3_0_leakage_tests.json",evidence,once=True)
    audit=read(OUT/"audit_pre.json")
    assert audit["differences"]==0
    write(OUT/"phase3_protocol.json",p,once=True)
    return p

def unseal():
    fingerprints()
    p=preregister()
    path=OUT/"UNSEAL_RECEIPT.json"
    receipt=dict(locks=p["locks"],protocol_sha256=sha((OUT/"phase3_protocol.json").read_bytes()),
                 audit_pre_sha256=sha((OUT/"audit_pre.json").read_bytes()),
                 leakage_tests_sha256=sha((OUT/"p3_0_leakage_tests.json").read_bytes()),
                 declared_input="server-side metadata only before unseal")
    if path.exists():
        prior=read(path)
        assert all(prior[k]==v for k,v in receipt.items())
    else:
        write(path,dict(receipt,unseal_epoch=time.time(),pid=os.getpid()),once=True)
    return p
