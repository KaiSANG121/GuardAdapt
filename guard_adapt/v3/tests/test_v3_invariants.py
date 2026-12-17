"""Hard gates on the actual resident checkpoint and the held-out manifest guard."""
from contextlib import ExitStack
import json
import math
from unittest.mock import patch

import jax
import numpy as np
import pytest
import torch
from guard_adapt.v3.policy_arm_c import ResidentPolicy, adapter_disabled, get_resident
from guard_adapt.v3.benchmark_v3 import fixture_data, train_fixture, physical
from guard_adapt.v3.inventory_v3 import OUT, write
from guard_adapt.v3.seal_v3 import SealV3, SealedAccess, install


def keep(name, details):
    p = OUT/'part1_invariant_details.json'
    data = json.loads(p.read_text()) if p.is_file() else {}
    data[name] = details
    write(p,data)


@pytest.mark.parametrize('name,n',[('test_sealed',290),('noise_sealed',80),('sanity_sealed',60)])
def test_seals(name,n):
    production = install()
    guard = SealV3.for_test()
    rows = guard.manifest_rows[name]
    assert len(rows) == n and production.sealed_hits == 0
    for row in rows:
        with pytest.raises(SealedAccess):
            guard.assert_open(row['variant_id'],row['init_index'])
    assert guard.sealed_hits == n and production.sealed_hits == 0
    keep('seal_'+name, {'rejected_before_payload_access':n, 'production_hits':production.sealed_hits})


def test_one_bit_human_feedback():
    from guard_adapt.v3.monitor_v3 import feedback_err
    assert feedback_err(alarmed=True, autonomous_success=False, rescued=True) is None
    assert feedback_err(alarmed=False, autonomous_success=True) == 0
    assert feedback_err(alarmed=True, autonomous_success=False, human_confirmed_false_alarm=True) == 1
    assert feedback_err(alarmed=False, autonomous_success=False) is None
    keep('one_bit_feedback',{'rescued':None,'autonomous_success':0,'confirmed_false_alarm':1,'unlabelled_failure':None})


@pytest.fixture(scope='module')
def policy():
    install()
    model = get_resident()
    yield model
    model.set_arm('Base')


@torch.no_grad()
def original(policy, batch, noise, *, bypass):
    captures = []
    def capture(mod, args):
        if not any(l.enabled for l in policy.adapters.values()):
            captures.append(args[0].detach().cpu())
    with policy.lm.layers[15].register_forward_pre_hook(capture):
        x, z = ResidentPolicy.sample(policy, batch, noise, bypass=bypass)
    assert len(captures)==1
    return x, z, captures[0]


@torch.no_grad()
def measured(policy, batch, noise):
    tower = policy.net.paligemma_with_expert.paligemma.model.vision_tower
    tower_count = [0]
    hidden = []
    visited = []
    def count_vision(*_):
        tower_count[0] += 1
    def record_layer(index):
        def capture(module, args, kwargs, result):
            if any(l.enabled for l in policy.adapters.values()):
                return
            visited.append(index)
            assert kwargs['use_cache'] is False and kwargs['past_key_value'] is None
            if index == 14:
                hidden.append(result[0].detach().cpu())
        return capture
    with ExitStack() as stack:
        stack.enter_context(tower.register_forward_hook(count_vision))
        for i, layer in enumerate(policy.lm.layers):
            stack.enter_context(layer.register_forward_hook(record_layer(i),with_kwargs=True))
        step = stack.enter_context(patch.object(policy.net,'denoise_step',wraps=policy.net.denoise_step))
        x,z = policy.sample(batch,noise,bypass=True)
    assert step.call_count == 10
    assert visited == list(range(15)), visited
    assert len(hidden) == 1 and tower_count[0] == len(batch.images)
    return x,z,hidden[0],tower_count[0]


def max_delta(a,b):
    return float((a.float()-b.float()).abs().max().item())


@pytest.mark.parametrize('arm',['C','D'])
def test_trained_cache_and_zero_drift(policy, arm):
    held, _, _ = fixture_data()
    prepared = [policy.prepare(obs) for obs in held]
    batch = jax.tree.map(lambda *xs: torch.cat(xs,dim=0),*prepared)
    noise = torch.cat([policy._noise(260+i) for i in range(len(held))],dim=0)
    policy.set_arm('Base')
    base_x,base_z,base_hidden = original(policy,batch,noise,bypass=False)
    policy.set_arm(arm,seed=31415,bypass=True)
    try:
        updates = train_fixture(policy,5)
        assert updates['optimizer_steps']==5 and math.isfinite(updates['loss'])
        expected_x, expected_z, expected_hidden = original(policy,batch,noise,bypass=True)
        x,z,h15,visits = measured(policy,batch,noise)
        diff = dict(raw_action_max_abs=max_delta(expected_x,x),feature_max_abs=max_delta(expected_z,z),
                    raw_hidden15_drift=max_delta(base_hidden,h15),raw_hidden15_vs_old=max_delta(expected_hidden,h15),
                    monitor_drift=max_delta(base_z,z),trained_action_change=max_delta(base_x,x))
        physical_deltas=[]
        for i,single in enumerate(prepared):
            a = physical(policy,single,x[i:i+1]); b=physical(policy,single,expected_x[i:i+1])
            physical_deltas.append(float(np.abs(a-b).max()))
        diff['physical_action_max_abs']=max(physical_deltas)
        keep('arm_'+arm,{'measured':diff, 'real_update':updates,'tower_calls':visits,
                          'views':len(batch.images),'disabled_layers':list(range(15)),'held_observations':len(held)})
        assert diff['raw_action_max_abs'] < 1e-5 and diff['physical_action_max_abs'] < 1e-5, diff
        assert diff['feature_max_abs'] < 1e-5 and diff['trained_action_change'] > 0, diff
        assert diff['raw_hidden15_drift']==diff['raw_hidden15_vs_old']==diff['monitor_drift']==0., diff
        assert install().sealed_hits == 0
    finally:
        policy.set_arm('Base')
        torch.cuda.empty_cache()


def test_bypass_switch_and_stride(policy):
    obs = fixture_data()[0][0]
    policy.set_arm('C', seed=31415, bypass=False, monitor_stride=10)
    try:
        with patch.object(policy,'_monitor_layers',wraps=policy._monitor_layers) as monitor:
            a0, z0 = policy.predict(obs,seed=501,step=0)
            assert z0 is not None and monitor.call_count==0
            policy.bypass=True
            a5, z5 = policy.predict(obs,seed=501,step=5)
            assert z5 is None and monitor.call_count==0
            a10, z10 = policy.predict(obs,seed=501,step=10)
            assert z10 is not None and monitor.call_count==1
        assert np.max(np.abs(a0-a5)) < 1e-5 and np.max(np.abs(a5-a10)) < 1e-5
        keep('stride',{'tested_env_steps':[0,5,10],'bypass_calls':[0,0,1]})
    finally:
        policy.set_arm('Base')
