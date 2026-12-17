"""Preflight role and write boundaries, followed by full ledger and paired shadow invariants."""
import json
import os

import pytest

from .. import runtime
from ..preregister import leakage
from ..registration import PROTOCOL, build
from ..runtime import CODE, DEV, OUT, ROOT, digest, read
from ..seal import LeakageError, SealedV2Seal, registered
from . import amendment, runtime_patch


@pytest.fixture(autouse=True)
def isolate_test():
    runtime_patch.apply()
    runtime.isolate()


def test_static_registration_and_role_matrix():
    protocol = read(PROTOCOL)
    expected = build()
    # Normalize JSON tuples such as slot descriptors in the rebuilt registration.
    assert json.loads(json.dumps(expected)) == {key: protocol[key] for key in expected}
    assert leakage(protocol) == read(OUT / 's2_0_leakage_tests.json')
    assert amendment.original_chain()[PROTOCOL.name] == digest(PROTOCOL)
    assert registered().sealed_hits == 0
    assert runtime.FLOOR == 2_000_000_000 and runtime.LIMIT == 1_500_000_000


def test_preserved_strict_failure():
    archived = amendment.strict_archive()
    assert archived[amendment.CHECK.name] == amendment.STRICT_CHECK_SHA


@pytest.mark.parametrize('owner,free,ready', [('foreign', 45000, True), ('self', 45000, False),
                                                ('foreign', 44999, False)])
def test_shared_gpu_admission(monkeypatch, owner, free, ready):
    pid, uid = os.getpid(), os.getuid()
    values = {'--query-compute-apps=pid': f'{pid}\n{pid+1}', '--query-gpu=memory.free': str(free)}
    monkeypatch.setattr(runtime_patch, '_gpu_query', values.__getitem__)
    monkeypatch.setattr(runtime_patch, '_process_uid', lambda p: uid if owner == 'self' else uid+1)
    snapshot = runtime_patch.gpu_availability()
    assert snapshot['ready'] is ready and snapshot['min_free_mib'] == 45000
    assert snapshot['own_other_pids'] == ([pid+1] if owner == 'self' else [])
    assert snapshot['other_user_pids'] == ([pid+1] if owner == 'foreign' else [])


def test_preflight_physics_and_rgb_thresholds():
    import numpy as np
    from . import check
    images = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(4)]
    states = [np.zeros(2, dtype=np.float32) for _ in range(4)]
    def result():
        frames, trials = [], []
        for order, image, state in zip(check.ORDER, images, states, strict=True):
            sequence = [{check.IMAGE: image, check.WRIST: image.copy(), check.STATE: state} for _ in range(11)]
            frames.append(sequence)
            trials.append(dict(temperature=order, hashes=[check.fingerprints(f) for f in sequence]))
        return dict(trials=trials, **check.summarize(trials, frames))
    images[0][0, 0, 0] = 2
    case = result()
    assert case['unique_reset_hashes'][check.IMAGE] == 2
    amendment.check_case(case)
    images[0][0, 0, 0] = 3
    with pytest.raises(AssertionError):
        amendment.check_case(result())
    images[0][:] = 0
    states[0][0] = -0.0
    with pytest.raises(AssertionError):
        amendment.check_case(result())


def test_fail_closed_write_paths():
    for path in (DEV / 'forbidden-b2-test', ROOT / 'guard_adapt/v4/forbidden-b2-test',
                 ROOT / 'outputs/guard_adapt_v3/forbidden-b2-test'):
        with pytest.raises(PermissionError, match='Write outside sealed-v2 output'):
            with path.open('xb'):
                pass


def test_hardware_parent_channel_and_open_rpc(monkeypatch):
    import numpy as np
    from guard_adapt import env_loader as loader
    from ..wire.test_rpc import test_wire_roles
    from . import simulator

    test_wire_roles()
    p = read(PROTOCOL)
    test_gate = SealedV2Seal(p)
    clean = p['clean'][0]
    stream = p['folds'][p['fold_order'][0]]['stream'][0]
    # A private gate counts expected test denials separately from production.
    monkeypatch.setattr(simulator, 'registered', lambda: test_gate)
    packet = {}
    class TransportStub:
        def __init__(self, row, channel, paired=False):
            pass
    for attr, value in {'_checked': None, '_Channel': TransportStub, 'receive': lambda _: packet,
                        'subprocess': loader.subprocess, '_socket_endpoint': loader._socket_endpoint,
                        'OUT': loader.OUT, '_s2_configured': False, '_s2_hw_configured': False}.items():
        monkeypatch.setattr(loader, attr, value, raising=False)
    simulator.configure('episode')
    monkeypatch.setenv(simulator.ROLE, 'evaluate')
    loader._Channel(clean, 'episode')
    for row, channel, paired in ((clean, 'episode', True), (clean, 'renderer', False), (stream, 'episode', False)):
        with pytest.raises(LeakageError):
            loader._Channel(row, channel, paired)
    packet.update(command='open', row=np.asarray(json.dumps(clean)), paired=True)
    with pytest.raises(LeakageError):
        loader.receive(None)
    packet['paired'] = False
    assert loader.receive(None) is packet
    monkeypatch.setenv(simulator.ROLE, 'deploy')
    loader._Channel(stream, 'episode', True)
    with pytest.raises(LeakageError):
        loader._Channel(clean, 'renderer')
    assert test_gate.sealed_hits == 5 and registered().sealed_hits == 0


def test_completed_ledger_and_resources():
    from .audit import no_residue
    audit = read(OUT / 'sealed_v2_ledger_audit.json')
    assert (audit['main_streams'], audit['safety_streams'], audit['checkpoints']) == (72, 16, 160)
    assert no_residue() and audit['production_denials'] == registered().sealed_hits == 0
    assert audit['minimum_free_bytes'] > runtime.FLOOR and audit['peak_bytes'] < runtime.LIMIT
    amendment.validate()


def test_completed_reset_and_shadow_evidence():
    from ..frozen.adaptation import bill
    protocol = read(PROTOCOL)
    root = OUT / 'reset_fingerprints'
    manifests = [read(path) for path in root.glob('*.json')]
    identities = {tuple(item['identity']) for item in manifests}
    assert len(manifests) == len(identities)
    for item in manifests:
        assert set(item['observations']) == amendment.FIELDS
        attachment = item['rgb_reference']
        assert digest(root / attachment['path']) == attachment['sha256']
    all_seen = set()
    keys = ('variant_id', 'init_index', 'seed')
    for path in (OUT / 'base').glob('*/episode-*.json'):
        row = read(path)['instance']
        all_seen.add(tuple(row[key] for key in keys))
    for group, fold in protocol['folds'].items():
        low = fold['kind'] in ('light', 'background')
        for folder in (OUT / 'streams').glob('*/' + group + '/seed-*'):
            paired = set()
            for path in folder.glob('stream-*.json'):
                row = read(path)
                all_seen.add(tuple(row['instance'][k] for k in keys))
                if not (low and row['called']):
                    continue
                suffix = path.name.removeprefix('stream-')
                initial_path = folder / ('initial-call-' + suffix)
                initial = read(initial_path)
                shadow = read(folder / ('shadow-' + suffix))
                initial_rec, shadow_rec = initial['record'], shadow['record']
                assert initial['bill'] == bill([initial_rec]) and initial_rec['human_steps'] == row['human_steps']
                assert initial_rec['instance'] == shadow_rec['instance'] == row['instance']
                assert initial['weight_sha256'] == shadow['weight_sha256']
                assert len(initial['weight_sha256']) == len(initial['sample_sha256']) == 64
                assert initial['raw_samples']['bytes'] > 0 and initial['raw_samples']['human_count'] == row['eligible_samples_before_pv']
                assert shadow['initial_call_sha256'] == digest(initial_path)
                primary_alarm = initial_rec['first_alarm']
                shadow_alarm = shadow_rec['first_alarm']
                assert shadow['primary_first_alarm'] == primary_alarm == row['first_alarm']
                assert shadow['shadow_first_alarm'] == shadow_alarm
                assert shadow['first_alarm_delta'] == (None if shadow_alarm is None else shadow_alarm - primary_alarm)
                assert shadow_rec['success'] == shadow['shadow_success'] == row['shadow_success']
                paired.add(suffix)
            assert paired == {p.name.removeprefix('initial-call-') for p in folder.glob('initial-call-*.json')}
            assert paired == {p.name.removeprefix('shadow-') for p in folder.glob('shadow-*.json')}
    assert all_seen == identities
