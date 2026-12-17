"""Five mandatory tests against the actual resident checkpoint and simulator."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib
import json
import os
import time
from unittest.mock import patch

import numpy as np
import torch

from guard_adapt.clean_pools import clean_examples, clean_observations
from guard_adapt import env_loader
from guard_adapt.model import get_model
from guard_adapt.runtime import OUTPUT
from openpi.models_pytorch import preprocessing_pytorch

REPORT = {"tests": {}, "timings": {}, "drift": {}, "status": "RUNNING", "pid": os.getpid()}
RESULT = OUTPUT / "step2_invariants.json"


def persist():
    staged = RESULT.with_suffix(".tmp")
    with staged.open("w") as f:
        json.dump(REPORT, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(staged, RESULT)


@contextmanager
def measurement(name):
    data = {"status": "RUNNING"}
    REPORT["tests"][name] = data
    persist()
    try:
        yield data
    except Exception as exc:
        data.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        data["status"] = "PASS"
    finally:
        states = [t["status"] for t in REPORT["tests"].values()]
        REPORT["status"] = ("FAIL" if "FAIL" in states else "PASS" if states.count("PASS") == 5 else "RUNNING")
        persist()


@lru_cache(maxsize=1)
def examples():
    rows = clean_examples(n=200)
    assert len(rows) == 200
    return rows


def max_abs(a, b):
    return float(np.max(np.abs(a-b)))


def test_action_norm_roundtrip_and_loss():
    with measurement("test_action_norm_roundtrip_and_loss") as data, torch.no_grad():
        m = get_model()
        m.set_arm("Base")
        obs, actions = examples()[0]
        observation = m.prepare(obs)
        norm = m.normalize(actions)
        assert torch.count_nonzero(norm[..., 7:]) == 0
        decoded = m.native._output_transform({"actions": norm.cpu().numpy()[0],
                                              "state": observation.state[0].cpu().numpy()})["actions"]
        error = max_abs(decoded, actions)
        # Check actual preprocessing at the deepest entry used by native forward.
        native_preprocess = preprocessing_pytorch.preprocess_observation_pytorch
        with patch.object(preprocessing_pytorch, "preprocess_observation_pytorch", wraps=native_preprocess) as preprocess:
            losses = m.net.forward(observation, norm, m._noise(391), torch.tensor([0.33], device=m.device))
        flags = [c.kwargs["train"] for c in preprocess.call_args_list]
        loss = losses[:, :len(actions), :7].mean()
        data.update(max_abs_roundtrip=error, preprocessing_train_flags=flags,
                    native_forward_shape=list(losses.shape), valid7_mean_loss=float(loss))
        assert flags == [False]
        assert losses.shape == (1, 10, 32)
        assert torch.isfinite(loss) and error < 1e-5
        # Native inference decodes in the same physical coordinates as the shared sampler.
        noise = m._noise(391)[0].cpu().numpy()
        native = m.native.infer(obs, noise=noise)["actions"]
        predicted = m.predict(obs, 391)[0]
        data["native_infer_max_abs"] = max_abs(native, predicted)
        assert data["native_infer_max_abs"] < 1e-5


@lru_cache(maxsize=1)
def drift_experiment():
    m = get_model()
    all_examples = examples()
    # Eight distinct, fixed evaluation states disjoint from the update samples.
    held = [x[0] for x in all_examples[:8]]
    def digest(obs):
        h = hashlib.sha256()
        for key in ("observation/image", "observation/wrist_image", "observation/state"):
            h.update(np.asarray(obs[key]).tobytes())
        h.update(obs["prompt"].encode())
        return h.hexdigest()
    assert len({digest(obs) for obs in held}) == 8
    m.set_arm("Base")
    seeds = tuple(range(110, 118))
    baseline = [m.predict(obs, seed) for obs, seed in zip(held, seeds, strict=True)]
    results = {}
    try:
        for arm in "ABCD":
            m.set_arm(arm, seed=1123)
            zero_b = all(torch.count_nonzero(layer.b) == 0 for layer in m.adapters.values())
            zero_actions, _ = m.predict(held[0], seeds[0])
            update = m.update(all_examples[8:28], steps=5, seed=708)
            # Compare 8 monitored features from the real inference route, with their
            # actual floating-point precision preserved all the way through pooling.
            observed = []
            for obs, seed in zip(held, seeds, strict=True):
                with patch.object(m.lm, "forward", wraps=m.lm.forward) as prefix_calls:
                    result = m.predict(obs, seed)
                assert prefix_calls.call_count == (2 if arm == "C" else 1)
                observed.append(result)
            active_error = max(max_abs(base_a, act_a) for (base_a,_), (act_a,_) in zip(baseline, observed))
            disabled, _ = m.predict_base(held[0], seeds[0])
            drift = max(max_abs(base_z, z) for (_,base_z), (_,z) in zip(baseline, observed))
            with torch.no_grad():
                unbypassed = max(max_abs(base_z, m.prefix(m.prepare(obs), tap=True)[1][0].cpu().numpy())
                                 for obs, (_,base_z) in zip(held, baseline)) if arm == "C" else drift
            result = {"zero_initialized": bool(zero_b), "zero_init_action_max_abs": max_abs(zero_actions, baseline[0][0]),
                      "adapter_disabled_action_max_abs": max_abs(disabled, baseline[0][0]),
                      "adapted_action_max_abs": active_error, "monitor_max_abs": drift,
                      "unbypassed_feature_max_abs": unbypassed, "steps": update["steps"], "observations": len(held),
                      "prefix_forwards_per_prediction": (2 if arm == "C" else 1), "layers": len(m.adapters),
                      "trainable_parameters": sum(layer.a.numel()+layer.b.numel() for layer in m.adapters.values()),
                      "mean_loss": update["loss"]}
            REPORT["drift"][arm] = results[arm] = result
            persist()
    finally:
        m.set_arm("Base")
    return results


def test_lora_zero_init_and_bypass():
    with measurement("test_lora_zero_init_and_bypass") as data:
        for arm, rec in drift_experiment().items():
            assert rec["steps"] == 5 and rec["adapted_action_max_abs"] > 0, arm
            assert rec["zero_initialized"] and rec["zero_init_action_max_abs"] < 1e-5, arm
            assert rec["adapter_disabled_action_max_abs"] < 1e-5, arm
        data["arms"] = list("ABCD")


def test_zero_feature_drift():
    with measurement("test_zero_feature_drift") as data:
        actual = drift_experiment()
        for arm in "ABC":
            assert actual[arm]["monitor_max_abs"] == 0.0, (arm, actual[arm])
        assert actual["C"]["unbypassed_feature_max_abs"] > 0
        assert actual["D"]["monitor_max_abs"] > 0
        data["tap"] = "valid-token mean lm.hidden_states[15] in float32"


def test_clean_oracle_state_sync():
    with measurement("test_clean_oracle_state_sync") as data:
        # Reopen simulators for the paired renderer audit on the current code.
        measurements = importlib.reload(env_loader).sync_audit_four()
        data["classes"] = measurements
        assert set(measurements) == {"camera", "background", "noise", "light"}
        for kind, values in measurements.items():
            for name in ("proprio_max_abs", "object_xyz_max_abs", "object_rotation_max_abs", "flat_state_max_abs"):
                assert values[name] < 1e-6, (kind, name, values[name])
            assert values["clean_engine"] == "original" and values["clean_rgb_equal"], kind


def test_update_latency_and_vram():
    with measurement("test_update_latency_and_vram") as data:
        m = get_model()
        samples = examples()
        clean = clean_observations(n=64)
        assert len(samples) == 200 and len(clean) == 64
        anchors = [m.make_anchor(obs, 3010+i) for i,obs in enumerate(clean)]
        data.update(human_frames=len(samples), anchor_frames=len(anchors),
                    rescue_source="200 distinct simulated rescue samples from successful clean dev_train replay",
                    anchor_source="64 unlabeled clean dev_train observations; frozen pseudo-actions",
                    timing_scope="synchronized wall time for 100 optimizer steps including all update prefix-cache misses",
                    inference_scope="synchronized single-observation 10-action policy query including monitoring")
        try:
            for arm in "ABC":
                m.set_arm(arm, seed=1123)
                metrics = m.update(samples, anchors=anchors, steps=100, seed=933)
                queries = []
                for i in range(8):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    m.predict(samples[i][0], 2911+i)
                    torch.cuda.synchronize()
                    queries.append(1000*(time.perf_counter()-begin))
                report = dict(metrics, update_seconds=metrics["seconds"], inference_ms=float(np.mean(queries)),
                              inference_ms_each=queries, allocated_and_inference_peak_bytes=torch.cuda.max_memory_allocated())
                REPORT["timings"][arm] = report
                persist()
                assert report["steps"] == 100 and report["update_seconds"] > 0
                assert report["peak_bytes"] > 0 and report["inference_ms"] > 0 and np.isfinite(report["loss"])
        finally:
            m.set_arm("Base")

