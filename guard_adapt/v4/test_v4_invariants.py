"""Tests use the Dev runtime, including a trained real Arm C for GPU parity."""
from unittest.mock import patch

from .runtime import OUT, ROOT, configure, read, write


def test_seal_and_writes():
    import pytest
    from guard_adapt.v3.seal_v3 import SealV3, SealedAccess
    guard = configure()
    test_guard = SealV3.for_test()
    for rows in test_guard.manifest_rows.values():
        for row in rows:
            with pytest.raises(SealedAccess):
                test_guard.assert_open(row["variant_id"],row["init_index"])
    assert guard.sealed_hits==0 and test_guard.sealed_hits==430
    for p in (ROOT/"guard_adapt/v3/phase3/forbidden",OUT.parent/"forbidden"):
        with pytest.raises(PermissionError):
            p.open("xb")
    import os
    parent=os.open(ROOT,os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(PermissionError):
            os.open("forbidden-v4",os.O_CREAT | os.O_EXCL | os.O_WRONLY,dir_fd=parent)
    finally:
        os.close(parent)
    for name in ("phase3_sealed","phase3_sealed_fair"):
        with pytest.raises(PermissionError):
            (OUT.parent.parent/"guard_adapt_v3"/name/"forbidden").open()
    return

def verify_model(model):
    from guard_adapt.v3.baselines import test_phase2b_invariants as historical
    import os
    destination = OUT/"runtime/v42_model_check" if os.environ.get("GUARD_ADAPT_VERSION") == "4.2" else OUT
    destination.mkdir(parents=True,exist_ok=True)
    with patch.object(historical,"isolate",configure), patch.object(historical,"OUT",destination):
        historical.test_merged_real(model)
    evidence=read(destination/"b0_invariants.json")
    from collections import Counter
    import torch
    merged=[layer for layer in model.adapters.values() if layer._merged_weight is not None]
    assert merged and all(layer._merged_weight.dtype==layer.base.weight.dtype for layer in merged)
    assert any(layer._merged_weight.dtype==torch.bfloat16 for layer in merged)
    evidence["merged_weights_by_dtype"]=dict(Counter(str(layer._merged_weight.dtype) for layer in merged))
    write(destination/"b0_invariants.json",evidence)
    assert evidence["hidden15_drift"]==0.0 and evidence["pass"]
    return evidence

def test_real_merged_bfloat16():
    from guard_adapt.v4.gpu import resident_policy
    verify_model(resident_policy())

if __name__=="__main__":
    from .gpu import initialize
    from .runtime import progress
    initialize()
    from guard_adapt.v3.merged_lora import MergedPolicy
    test_seal_and_writes()
    model=MergedPolicy()
    evidence=verify_model(model)
    progress("gpu_invariants_pass",drift=evidence["hidden15_drift"],action_error=evidence["physical_action_max_abs"])

def test_filtered_costs_and_fallback_boundaries():
    import numpy as np
    from .adaptation import admit, bill
    r=dict(called=True,late_fragment=False,human_steps=120,release_reason="budget",ema_delta=0.,
           rescue_ema=[(0,.5),(20,.4),(35,.42),(120,.4)])
    samples=[(i,np.zeros((min(10,120-i),7))) for i in range(120)]
    empty,streak,label=admit(r,samples,0,True)
    assert empty==[] and label=="no_progress"
    kept,streak2,label2=admit(r,samples,streak,True)
    assert streak2==0 and label2=="cold_start_fallback" and r["fallback_interval"]==[20,35]
    assert kept[0][0]==20 and kept[-1][0]==34 and len(kept[-1][1])==1
    assert bill([dict(r,admission=label),dict(r,admission=label2)])==dict(
        calls=2,human_steps=240,n_deploy=2,rejected_calls=1,fallbacks=1)
    certified=dict(r,ema_delta=.03)
    assert len(admit(certified,samples,0,True)[0])==120
    late=dict(r,late_fragment=True,human_steps=5,release_reason="success",rescue_ema=[(0,.3),(5,.3)])
    assert len(admit(late,samples[:5],0,True)[0])==5
    assert admit(late,samples[:5],0,False)[0]==[]


def test_aci_feedback_bounds():
    from .adaptation import Feedback
    f=Feedback(list(range(69)),.15,.015)
    actual=Feedback(list(range(69)),.15,.015)
    assert actual.finish(True,False,confirmed_false_alarm=True)==1
    assert actual.finish(True,True,confirmed_false_alarm=False) is None
    tau=f.threshold()
    assert f.finish(True,True,"moving_agreement")==1 and f.threshold()>=tau
    alpha=f.alpha
    assert f.finish(True,True,"inconclusive") is None and f.alpha==alpha
    assert f.finish(False,True,"autonomous_success")==0 and f.alpha>alpha
    for _ in range(99):
        f.finish(False,False,"missed_failure")
    assert f.alpha==.30
    for _ in range(99):
        f.finish(True,True,"moving_agreement")
    assert f.alpha==.05

def test_decision_pairing_and_ratio():
    import pytest
    from .decision import paired,rohe_test
    key=lambda i: dict(instance_id=f"test-{i}",seed=i,success=i<5)
    ref=[key(i) for i in range(20)]
    obs=[dict(r,success=i<10) for i,r in enumerate(ref)]
    block=lambda rr,g,s:dict(cohorts={"main":{"episodes":rr}},net_ood_episodes=g,bill={"human_steps":s})
    a,b=block(obs,5,100),block(ref,0,200)
    assert paired(a,b,"main")==dict(n_pairs=20,lost=0,gained=5,p_exact=.0625)
    with pytest.raises(AssertionError):
        paired(a,block(ref[::-1],0,1),"main")
    trial=rohe_test([a]*3,[b]*3)
    assert trial["p"]==.125 and trial["delta"]==.05


def test_capped_budget_on_committed_stream():
    from .decision import budget_complete
    configure()
    folder = OUT/"streams/v4-original/camera_view311/seed-0"
    cells = read(folder/"stream.json")["cells"]
    roster_size = len(read(folder/"protocol.json")["roster"])
    assert budget_complete(cells["5"], roster_size)
    exhausted = cells["10"]
    assert exhausted["actual_k"] == 5 and exhausted["target"] == 10
    assert budget_complete(exhausted, roster_size)
    partial = dict(exhausted, bill=dict(exhausted["bill"], n_deploy=roster_size - 1))
    assert not budget_complete(partial, roster_size)
    assert not budget_complete(dict(exhausted, actual_k=11), roster_size)


def test_v41_requires_original_schedule_and_passing_cpu_gate():
    import pytest
    from . import stream as streams

    configure()
    args = (None, None, {}, [], "camera_view311", {}, 0, "v4.1", "E2")
    with pytest.raises(ValueError, match="original"):
        streams.stream(*args, vs="VS-1")
    failed = dict(status="FAIL", phase_b_released=False)
    with patch.object(streams, "read", return_value=failed):
        with pytest.raises(RuntimeError, match="Phase A"):
            streams.stream(*args, vs="original")
