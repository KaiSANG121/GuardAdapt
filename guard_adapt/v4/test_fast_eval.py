"""Regression checks for holdout-only actions, fixed shapes, and episode-local seeds."""
from unittest.mock import patch
import pytest

from . import fast_eval


@pytest.fixture(scope="module", autouse=True)
def protected_dev_runtime():
    guard = fast_eval.configure()
    yield
    assert guard.sealed_hits == 0


class CounterPolicy:
    def __init__(self):
        self.calls = []

    def predict_many(self, observations, seeds, *, monitor):
        self.calls.append((observations, seeds, monitor))
        return [(obs + seed, None) for obs, seed in zip(observations, seeds, strict=True)]


@pytest.mark.parametrize("micro", [4])
@pytest.mark.parametrize("live", range(1, 9))
def test_fixed_micro_shapes_padding_and_order(micro, live):
    policy = CounterPolicy()
    obs = list(range(live))
    seeds = [100+i for i in range(live)]
    results = fast_eval.predict(policy, obs, seeds, micro)
    assert results == [(a+b, None) for a,b in zip(obs, seeds, strict=True)]
    assert len(policy.calls) == (live+micro-1)//micro
    for i,(batch, draws, monitor) in enumerate(policy.calls):
        start = i*micro
        expected = [min(start+j, live-1) for j in range(micro)]
        assert monitor is False
        assert batch == [obs[j] for j in expected]
        assert draws == [seeds[j] for j in expected]


def test_rollout_uses_same_seed_chunk_and_terminal_step_as_legacy():
    import numpy as np
    from types import SimpleNamespace
    from guard_adapt.screen_shifts_and_probe import stable_seed
    row = dict(variant_id="dev/example", init_index=2, seed=17)
    actions = np.arange(70).reshape(10,7)
    class ShortEpisode:
        def __init__(self):
            self.count = 0

        def step_chunk(self, actual):
            assert np.array_equal(actual, actions[:5])
            self.count += 1
            return {}, self.count == 2, 3 if self.count == 2 else 5

    ep = fast_eval.Episode.__new__(fast_eval.Episode)
    ep.row, ep.env, ep.t = row, ShortEpisode(), 0
    assert ep.seed() == stable_seed("policy", 17, 0)
    assert ep.advance((actions, None)) is None
    assert ep.seed() == stable_seed("policy", 17, 5)
    with patch.object(fast_eval, "configure", return_value=SimpleNamespace(sealed_hits=0)):
        assert ep.advance((actions, None)) == dict(instance=row, instance_id="dev/example#init=2",
                                                   seed=17, steps=8, success=True, sealed_hits=0)
    with pytest.raises(AssertionError):
        ep.advance((actions, object()))


def test_micro8_is_rejected():
    with pytest.raises(ValueError):
        fast_eval.predict(CounterPolicy(), list(range(8)), list(range(8)), 8)


def test_p_overlaps_other_buffer_without_extra_policy_threads():
    from threading import Event, current_thread, main_thread
    from unittest.mock import patch
    entered, release = Event(), Event()
    class MockEpisode:
        def __init__(self, row):
            self.obs = row

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def seed(self):
            return self.obs

        def advance(self, actions):
            if self.obs < 4:
                entered.set()
                assert release.wait(3)
            return self.obs

    def predict(model, obs, seeds, micro):
        assert current_thread() is main_thread()
        assert micro == 4 and obs == seeds
        if obs[0] == 4:
            assert entered.wait(3)
            release.set()
        return obs

    stats = dict(peak_active=0,min_available_bytes=2**40,inferences_started_with_other_buffer_busy=0)
    result = {}
    with patch.object(fast_eval, "Episode", MockEpisode), patch.object(fast_eval, "predict", predict), \
         patch.object(fast_eval, "available_ram", return_value=2**40), patch.object(fast_eval, "_trim_idle"):
        fast_eval._run_buffers(None, list(range(8)),list(range(8)),8,stats,result.__setitem__)
    assert result == {i:i for i in range(8)}
    assert stats["peak_active"] == 8 and stats["inferences_started_with_other_buffer_busy"] > 0
