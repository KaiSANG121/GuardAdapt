"""Real resident, trained Arm C, identical observations, seeds and native decoder."""
from guard_adapt.v3.baselines.phase2b_paths import OUT, isolate, write


def test_merged_real(policy=None):
    guard = isolate()
    from guard_adapt.v3.benchmark_v3 import fixture_data, train_fixture
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.model import adapter_disabled
    import numpy as np
    import torch

    if policy is None:
        policy = MergedPolicy()
    obs = fixture_data()[0]
    policy.set_arm("C", 31415)
    def hidden():
        with adapter_disabled(policy), torch.no_grad():
            shared = policy.encode_frozen_vision(policy.prepare(obs[0]))
            return policy.run_lm_from_vision(shared, tap=True).hidden_states[15].cpu()
    before = hidden()
    policy.predict(obs[0], 260)
    assert any(l._merged_weight is not None for l in policy.adapters.values())
    update = train_fixture(policy, 5)
    assert all(l._merged_weight is None for l in policy.adapters.values())
    drift = float((hidden().float()-before.float()).abs().max())
    def compare():
        with policy.merging(False):
            expected = [policy.predict(o,260+i) for i,o in enumerate(obs)]
        observed = [policy.predict(o,260+i) for i,o in enumerate(obs)]
        return dict(physical_action_max_abs=float(max(np.max(np.abs(x[0]-y[0])) for x,y in zip(expected,observed))),
                    monitor_feature_max_abs=float(max(np.max(np.abs(x[1]-y[1])) for x,y in zip(expected,observed))))
    results = compare()
    result = dict(**results, hidden15_drift=drift, real_training=update, observations=len(obs), sealed_hits=guard.sealed_hits)
    result["pass"] = bool(update["optimizer_steps"]==5 and drift==0 and results["physical_action_max_abs"] < .005
                          and results["monitor_feature_max_abs"] == 0 and guard.sealed_hits==0)
    write(OUT/"b0_invariants.json",result)
    assert result["pass"], result

def test_flow_reverse_euler_receipt():
    """Validate the physical round trip recorded by the resident production worker."""
    import json
    guard=isolate()
    with (OUT/"b2_flowdagger.json").open() as f:
        result=json.load(f)
    check=result["inversion"]
    assert result["sealed_hits"]==guard.sealed_hits==0
    assert check["dimensions"]==7 and check["steps_each_direction"]==10
    assert len(set(map(tuple,check["instances_and_dense_offsets"])))==8
    assert len(check["per_sample_physical_mae"])==8 and check["trainable_backbone_parameters"]==0
    assert check["passed"] and check["pooled_physical_mae"]<.05, check
