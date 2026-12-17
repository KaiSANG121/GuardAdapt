"""Audited, atomic four-lane evaluation and paired statistics in manifest order."""
import gc
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

from guard_adapt import screen_shifts_and_probe as screen
from guard_adapt.aci_monitor import conformal_threshold
from guard_adapt.gate0a_v2 import selected_config
from guard_adapt.gate0b_online_lora_pilot import PairedInference
from guard_adapt.pilot_data import ident, json_file
from guard_adapt.v3.seal_v3 import SealV3
from guard_adapt.v3.inventory_v3 import OUT


def check(row):
    guard = SealV3.from_disk()
    guard.assert_open(row['variant_id'], row['init_index'], row.get('seed'))
    if row.get('task') and row['variant_id'] != 'libero_10/' + row['task']:
        guard.assert_open('libero_10/' + row['task'], row['init_index'])


class _TraceEpisode(screen._Episode):
    def __init__(self, model, row):
        check(row)
        super().__init__(model, row)
        self.trace = {k: [] for k in ('t','p','proprio','ema_dd','ratio60')}
        original = self.monitor.update
        def measure(t, p, proprio):
            out = original(t, p, proprio)
            ratio = sum(self.monitor.channels.coupled) / 12 if t >= 60 else 0.
            for name, value in zip(self.trace,(int(t),float(p),np.asarray(proprio).tolist(),
                                                float(out['drawdown']),float(ratio))):
                self.trace[name].append(value)
            return out
        self.monitor.update = measure

    def advance(self,args):
        rec = super().advance(args)
        if rec is not None:
            rec['monitor_trace'] = self.trace
        return rec


class _Lanes(PairedInference):
    def __init__(self, policy):
        super().__init__(policy)
        self.micro = 4
        self.retries = []

    def predict_many(self, observations, seeds):
        n = len(observations)
        assert 0 < n <= self.width
        obs = list(observations) + [observations[-1]]*(self.width-n)
        noise = list(seeds) + [seeds[-1]]*(self.width-n)
        while True:
            try:
                results = []
                for i in range(0,self.width,self.micro):
                    results.extend(self.policy.predict_many(obs[i:i+self.micro],noise[i:i+self.micro]))
                return results[:n]
            except torch.OutOfMemoryError as exc:
                self.retries.append({'inference_batch':self.micro,'error':str(exc)})
                if self.micro == 1:
                    raise
            self.micro //= 2
            gc.collect()
            torch.cuda.empty_cache()


def evaluate(model, folder, roster, state=None):
    folder = Path(folder)
    roster = list(roster)
    expected = {ident(r):r for r in roster}
    assert len(expected) == len(roster)
    for row in roster:
        check(row)
    files = {ident(row):folder/f'episode-{idx:03d}.json' for idx,row in enumerate(roster)}
    done = {key:json.loads(path.read_bytes()) for key,path in files.items() if path.is_file()}
    for key,r in done.items():
        assert r['instance_id'] == key and r['instance'] == expected[key] and r['sealed_hits']==0
    lanes = _Lanes(model)
    def commit(r):
        k = ident(r['instance'])
        assert k in expected and k not in done and r['instance'] == expected[k] and r['sealed_hits']==0
        assert len(r['monitor_trace']['t']) == r['replans']
        record = dict(r, instance_id=k, inference_microbatch=lanes.micro, oom_retries=list(lanes.retries))
        json_file(files[k],record)
        done[k] = record
        if state:
            state('holdout_episode', path=str(files[k]), n=len(done), total=len(roster))
    with patch.object(screen,'_Episode',_TraceEpisode), patch.object(screen,'OUT',OUT):
        screen.autonomous_many(lanes,[r for r in roster if ident(r) not in done],commit,batch_size=4)
    return [done[ident(r)] for r in roster]


def ordered_history(path, roster):
    for row in roster:
        check(row)
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f]
    by_key = {r['instance_id']:r for r in rows}
    assert len(by_key) == len(rows) == len(roster)
    ordered = [by_key[ident(r)] for r in roster]
    assert all(e['instance']==r and e['sealed_hits']==0 for e,r in zip(ordered,roster,strict=True))
    return ordered


def proportion(n,d):
    if d == 0:
        return dict(numerator=n, denominator=d, fraction=None, wilson95=None)
    p, z = n/d, 1.959963984540054
    den = 1+z*z/d
    center = (p+z*z/(2*d))/den
    radius = z*math.sqrt(p*(1-p)/d+z*z/(4*d*d))/den
    return dict(numerator=n, denominator=d, fraction=p, wilson95=[max(0.,center-radius),min(1.,center+radius)])


def _auc(records,key):
    failed = [float(r[key]) for r in records if not r['success']]
    healthy = [float(r[key]) for r in records if r['success']]
    if not failed or not healthy:
        return None
    return sum((f>s)+.5*(f==s) for f in failed for s in healthy)/(len(failed)*len(healthy))


def summary(records):
    config = selected_config()
    assert records and all(type(r['success']) is bool and r['sealed_hits']==0 for r in records)
    n = len(records)
    successes = sum(r['success'] for r in records)
    modes = {}
    for name,gamma in (('static',0.),('aci_0.01',.01),('aci_0.015',.015)):
        alpha = config['alpha']
        false = detected = 0
        for r in records:
            threshold = conformal_threshold(config['risk_reference'],alpha) if gamma else config['threshold']
            flag = r['risk_peak'] > threshold
            if not gamma:
                assert flag == r['alarm'] == (r['first_alarm'] is not None)
            if r['success']:
                false += flag
                alpha += gamma*(config['alpha']-int(flag))
            else:
                detected += flag
        modes[name] = dict(recall=proportion(detected,n-successes),h_fpr=proportion(false,successes),
                           alpha_after=alpha, feedback='autonomous holdout success only; retrospective')
    weight = sum(r['replans'] for r in records)
    lat = sum(r['replans']*r['latency_ms'] for r in records)
    triggers = [r['first_alarm'] for r in records if not r['success'] and r['first_alarm'] is not None]
    return dict(sr=proportion(successes,n), fused_auroc=_auc(records,'risk_peak'),
                probe_auroc=_auc(records,'probe_score'), monitoring=modes,
                detected_failure_median_t=median(triggers) if triggers else None,
                inference_ms_per_replan=lat/weight, inference_ms_per_env_step_amortized=lat/sum(r['steps'] for r in records),
                inference_timing='four-lane batch wall time attributed to each replan, excludes simulation',
                episodes=[dict(instance_id=r['instance_id'],seed=r['instance']['seed'],success=r['success']) for r in records])


def paired(active, control):
    a = {(r['instance_id'],r['seed']):r['success'] for r in active['episodes']}
    c = {(r['instance_id'],r['seed']):r['success'] for r in control['episodes']}
    assert a.keys()==c.keys() and len(a)==len(active['episodes'])==len(control['episodes'])
    plus = sum(a[k] and not c[k] for k in a)
    minus = sum(c[k] and not a[k] for k in a)
    d = plus+minus
    p = min(1.,2*sum(math.comb(d,i) for i in range(min(plus,minus)+1))/2**d)
    return dict(n=len(a),wins=plus,losses=minus,delta_successes=plus-minus,
                delta_pp=100*(plus-minus)/len(a),mcnemar_exact_twosided_p=p)
