"""Cold/warm public observation determinism on the registered NVIDIA simulator."""

from datetime import datetime, timezone
from itertools import combinations
import os
from pathlib import Path
import secrets

from ..registration import PROTOCOL, RECEIPT
from ..replay.check import cases, fingerprints
from ..runtime import CODE, OUT, digest, initialize_libraries, read, write
from . import runtime_patch


ORDER = ["fresh", "warm", "fresh", "warm"]
STEPS = 10
IMAGE = "observation/image"
WRIST = "observation/wrist_image"
STATE = "observation/state"
FIELDS = (IMAGE, WRIST, STATE)
VENDOR_JSON = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
CHECK = OUT / "s2_hw_reset_determinism_check.json"
STRICT_FAILURE = "20261127T150545618842Z.json"
STRICT_FAILURE_SHA256 = "088c1e6fc6b5702599306434a3ac9388b761a106523273890a5e7e620992aedd"
THRESHOLDS = dict(state_reset_and_steps_bitwise_equal=True, state_max_abs=0.0, rgb_max_abs=2)


def prior_strict_failures():
    path = OUT / "hw_reset_validation_attempts" / STRICT_FAILURE
    if path.stat().st_mode & 0o777 != 0o444 or digest(path) != STRICT_FAILURE_SHA256 or read(path)["status"] != "FAIL":
        raise RuntimeError(f"Prior exact-reset failure does not match the preserved evidence: {path}")
    return {path.name: STRICT_FAILURE_SHA256}


def public_arrays(obs):
    import numpy as np
    frame = {key: np.ascontiguousarray(obs[key]).copy() for key in FIELDS}
    for key in (IMAGE, WRIST):
        if frame[key].dtype != np.uint8 or frame[key].ndim != 3 or frame[key].shape[-1] != 3:
            raise ValueError(f"Unexpected {key} layout: {frame[key].dtype} {frame[key].shape}")
    if not np.isfinite(frame[STATE]).all():
        raise ValueError("Nonfinite observation/state")
    return frame


def verify_hardware(probe):
    vendor, renderer = probe["gl_vendor"].lower(), probe["gl_renderer"].lower()
    if not all("nvidia" in name for name in (vendor, renderer)) or any(
        s in vendor + renderer for s in ("mesa", "llvmpipe")
    ):
        raise RuntimeError(f"Unexpected OpenGL implementation: {vendor}, {renderer}")
    if probe["llvmpipe_threads"] != [] or probe["egl_vendor_library"] != VENDOR_JSON:
        raise RuntimeError(f"Unexpected simulator EGL configuration: {probe}")
    paths = [Path(name) for name in probe["libraries"]]
    if not all(p.is_absolute() and p.is_file() for p in paths) or not any(
        "libegl_nvidia.so" in p.name.lower() for p in paths
    ):
        raise RuntimeError(f"NVIDIA EGL library is missing from the renderer mappings: {paths}")


def case_probes(directory, episode_pid, paired):
    probes = [read(p) for p in directory.glob("*.json")]
    episode = [p for p in probes if p["pid"] == episode_pid and p["role"] == "episode"]
    renderers = [p for p in probes if p.get("ppid") == episode_pid and p["role"] == "renderer"]
    if len(episode) != 1 or len(renderers) != int(paired):
        raise RuntimeError(f"Missing or ambiguous hardware evidence for episode PID {episode_pid}")
    for probe in episode + renderers:
        verify_hardware(probe)
    return episode + renderers


def summarize(trials, frames):
    import numpy as np
    reset_counts = {key: len({t["hashes"][0][key] for t in trials}) for key in FIELDS}
    reset_max = dict.fromkeys(FIELDS, 0.0)
    state_max = 0.0
    equal_state = True
    phases = [{key: dict(max_abs=0, sum_abs=0, values_compared=0, changed_values=0)
               for key in (IMAGE, WRIST)} for _ in ("reset", "steps")]
    paired_errors = []
    for a, b in combinations(range(len(trials)), 2):
        pair = dict(trial_indices=[a, b], frames=[])
        paired_errors.append(pair)
        for step in range(STEPS + 1):
            case_frame = {}
            pair["frames"].append(case_frame)
            for key in FIELDS:
                left, right = frames[a][step][key], frames[b][step][key]
                if left.shape != right.shape or left.dtype != right.dtype:
                    raise ValueError(f"Public observation layout changed: step {step}, {key}")
                dtype = np.float64 if key == STATE else np.int16
                diff = np.abs(np.subtract(left, right, dtype=dtype))
                maximum = diff.max().item()
                if step == 0:
                    reset_max[key] = max(maximum, reset_max[key])
                if key == STATE:
                    bits_equal = trials[a]["hashes"][step][key] == trials[b]["hashes"][step][key]
                    case_frame[key] = dict(max_abs=maximum, bitwise_equal=bits_equal)
                    if step > 0:
                        state_max = max(maximum, state_max)
                        equal_state = equal_state and bits_equal
                else:
                    total = int(diff.sum(dtype=np.int64))
                    changed = int(np.count_nonzero(diff))
                    case_frame[key] = dict(max_abs=maximum, sum_abs=total, values_compared=diff.size,
                                           changed_values=changed)
                    stats = phases[int(step > 0)][key]
                    stats["max_abs"] = max(maximum, stats["max_abs"])
                    stats["sum_abs"] += total
                    stats["changed_values"] += changed
                    stats["values_compared"] += diff.size
    for phase in phases:
        for stats in phase.values():
            stats["mean_abs"] = stats["sum_abs"] / stats["values_compared"]
    reset_state_equal = reset_counts[STATE] == 1
    passed = (reset_state_equal and reset_max[STATE] == 0 and equal_state and state_max == 0
              and all(s["max_abs"] <= THRESHOLDS["rgb_max_abs"] for phase in phases for s in phase.values()))
    return dict(unique_reset_hashes=reset_counts, reset_max_abs=reset_max, state_reset_bitwise_equal=reset_state_equal,
                state_steps_bitwise_equal=equal_state, state_steps_max_abs=state_max,
                rgb_reset=phases[0], rgb_steps=phases[1], paired_errors=paired_errors, passed=passed)


def run_case(loader, simulator, role, row, directory, hardware):
    import numpy as np
    trials, frames = [], []
    paired = role == "deploy"
    with simulator.mode(role):
        for idx, temperature in enumerate(ORDER):
            if temperature == "fresh":
                loader._close_idle_workers()
            with loader.VisualEnv(row, paired=paired) as env:
                sequence = [public_arrays(env.reset())]
                probes = case_probes(directory, env.worker.proc.pid, paired)
                for probe in probes:
                    hardware[probe["pid"]] = probe
                pids = [p["pid"] for p in probes]
                if idx and ((temperature == "warm" and pids != trials[-1]["pids"])
                            or (temperature == "fresh" and set(pids).intersection(trials[-1]["pids"]))):
                    raise RuntimeError(f"Simulator PIDs contradict the {temperature} trial ordering")
                for step in range(STEPS):
                    action = np.array([0., .04 if step < 5 else -.04, 0., 0., 0., 0., -1.], dtype=np.float32)
                    obs, _ = env.step(action)
                    sequence.append(public_arrays(obs))
                frames.append(sequence)
                trials.append(dict(temperature=temperature, pids=pids, hashes=[fingerprints(x) for x in sequence]))
    return dict(role=role, row=row, trials=trials, **summarize(trials, frames))


def main():
    runtime_patch.apply()
    try:
        admission = runtime_patch.shared_gpu_lock()
    except runtime_patch.GpuBusy as error:
        print(error, flush=True)
        raise SystemExit(75) from error
    strict_failures = prior_strict_failures()
    initialize_libraries()
    from guard_adapt import env_loader as loader
    from ..wire.compat import validate
    from . import simulator
    validate()
    simulator.configure()
    protocol = read(PROTOCOL)
    rows = list(cases(protocol))
    expected = {"clean", *protocol["fold_order"]}
    if (len(rows) != 11 or {name for name, _, _ in rows} != expected
            or "sanity_light_07" not in expected or not any(
                name == "sanity_light_08" and row["shift_id"] == "light_7" for name, _, row in rows)):
        raise RuntimeError("Incorrect preflight cohort")
    sources = [CODE / name for name in ("replay/rng.py", "replay/check.py", "hw_replay/runtime_patch.py",
                                         "hw_replay/simulator.py", "hw_replay/check.py")]
    token = secrets.token_hex(12)
    directory = OUT / "runtime/hw_probes" / token
    directory.mkdir(parents=True, exist_ok=False)
    previous = os.environ.get("GUARDADAPT_S2_HW_PROBE")
    os.environ["GUARDADAPT_S2_HW_PROBE"] = token
    result = dict(status="IN_PROGRESS", protocol_sha256=digest(PROTOCOL), unseal_sha256=digest(RECEIPT),
                  implementation={str(p.relative_to(CODE)): digest(p) for p in sources},
                  order=ORDER, fixed_action_steps=STEPS, cases={}, hardware=[], thresholds=THRESHOLDS,
                  gpu_admission=admission, prior_strict_failures=strict_failures,
                  error_definition="All six trial pairs at matched step. RGB means use all channel values, reported separately at reset and steps 1 through 10.")
    hardware = {}
    try:
        for name, role, row in rows:
            case = run_case(loader, simulator, role, row, directory, hardware)
            result["cases"][name] = case
            print(name, "reset", case["unique_reset_hashes"], "state", case["state_steps_max_abs"],
                  "reset_RGB", {k: (v["max_abs"], v["mean_abs"]) for k, v in case["rgb_reset"].items()},
                  "step_RGB", {k: (v["max_abs"], v["mean_abs"]) for k, v in case["rgb_steps"].items()},
                  "PASS" if case["passed"] else "FAIL", flush=True)
        failures = [name for name, case in result["cases"].items() if not case["passed"]]
        if failures:
            raise RuntimeError(f"Determinism thresholds failed for {failures}")
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        result.update(status="FAIL", error=repr(error), hardware=list(hardware.values()))
        write(OUT / "hw_reset_validation_attempts" / f"{stamp}.json", result, once=True, readonly=True)
        raise
    finally:
        loader._close_idle_workers()
        if previous is None:
            os.environ.pop("GUARDADAPT_S2_HW_PROBE", None)
        else:
            os.environ["GUARDADAPT_S2_HW_PROBE"] = previous
    result.update(status="PASS", hardware=list(hardware.values()))
    write(CHECK, result, once=True, readonly=True)
    print("Hardware preflight passed", digest(CHECK), flush=True)


if __name__ == "__main__":
    main()
