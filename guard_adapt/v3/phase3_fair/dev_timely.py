"""Sweep the FTA step on the two original Phase 2B development deployment rosters."""
import gzip
import json
import pickle
from pathlib import Path
from unittest.mock import patch

from .timelydagger_fair import BETAS, TAU_0, deploy, feedback, file_sha, load_lock, next_threshold, rules

DEV = Path(__file__).resolve().parents[3] / "outputs/guard_adapt_v3/phase3_fair_dev"
GROUPS = ("camera_view311", "noise40_moka")


def read(path):
    return json.loads(path.read_bytes())


def immutable(path, value):
    from guard_adapt.v3.inventory_v3 import write
    if path.exists():
        if value != read(path):
            raise ValueError(f"Restart protocol differs at {path}")
    else:
        write(path, value)


def legacy_evidence(group, roster, guard):
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.baselines.phase2b_paths import OUT as archive
    traces = []
    folder = archive / "cells/b1" / group / "seed-0"
    for idx, path in enumerate(sorted(folder.glob("stream-*.json"))):
        guard.check(roster[idx])
        rec = read(path)
        pv._check_record(rec, roster[idx])
        traces.append({k: rec[k] for k in ("instance_id", "success", "first_alarm", "called",
                                           "timing_feedback", "threshold_before", "threshold_after")})
    assert traces and traces[0]["threshold_before"] == TAU_0
    return dict(n=len(traces), calls=sum(r["called"] for r in traces),
                successes=sum(r["success"] for r in traces), tau_final=traces[-1]["threshold_after"],
                trace=traces)


def autonomous_shadow(model, row, bridge, tau, expected_alarm):
    """Measure the unassisted outcome from the same pre-update policy, instance and noise seeds."""
    from guard_adapt import diag_rollout, gate0a_v2
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge

    scorer = Bridge(bridge.mean, bridge.basis)
    first = None
    score = None

    class Capture:
        def predict(self, obs, seed):
            nonlocal score
            actions, z = model.predict(obs, seed)
            _, score = scorer.step(z)
            return actions, z

    class NoRescue(gate0a_v2.FrozenMonitor):
        def update(self, t, probability, state):
            nonlocal first
            out = super().update(t, probability, state)
            if first is None and score > tau:
                first = int(t)
            out["alarm"] = False
            return out

    with patch.object(gate0a_v2, "FrozenMonitor", NoRescue):
        rec, _, _ = diag_rollout.deploy(Capture(), row, noisy=False)
    if rec["called"] or first != expected_alarm or rec["instance"] != row:
        raise ValueError("Paired autonomous rerun failed pre-takeover replication")
    return dict(instance=row, first_crossing=first, success=rec["success"], steps=rec["steps"],
                sealed_hits=rec["sealed_hits"], source="same-policy autonomous rerun")


def trace_entry(rec, shadow, idx):
    entry = {k: rec[k] for k in ("instance_id", "called", "success", "first_alarm", "threshold_before",
                                 "threshold_after", "timing_feedback", "timing_reason", "human_steps",
                                 "effective_update")}
    return dict(episode=idx + 1, autonomous_success=shadow["success"], **entry)


def summarize(rows):
    failed = [r for r in rows if not r["autonomous_success"]]
    healthy = [r for r in rows if r["autonomous_success"]]
    called = [r for r in rows if r["called"]]
    return dict(episodes=len(rows), calls=len(called), false_negatives=sum(not r["called"] for r in failed),
                false_positives=sum(r["called"] for r in healthy), autonomous_failed=len(failed),
                autonomous_healthy=len(healthy), first_call_episode=called[0]["episode"] if called else None,
                proxy_steps=sum(r["human_steps"] for r in rows), successes=sum(r["success"] for r in rows),
                tau_final=rows[-1]["threshold_after"], effective_updates=sum(r["effective_update"] for r in rows),
                failed_episode_raises=sum(not r["success"] and r["threshold_after"] > r["threshold_before"]
                                          for r in rows), trace=rows)


def sample_data(directory, path, rec):
    if "data" not in rec:
        assert rec["human_samples"] == rec["success_samples"] == 0
        return [], []
    if rec["data"] != path.name or file_sha(path) != rec["samples_sha256"] or path.parent != directory:
        raise ValueError(f"Invalid deployment payload {path}")
    with gzip.open(path, "rb") as handle:
        human, success = pickle.load(handle)
    assert (len(human), len(success)) == (rec["human_samples"], rec["success_samples"])
    return human, success


def run_stream(model, roster, group, config, bridge, guard, setup):
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.baselines.online import store_payload
    from guard_adapt.v3.inventory_v3 import write
    from guard_adapt.v3.train_v3 import train_update
    from .dev_runtime import progress

    dest = DEV / "timely" / f"beta-{config['beta']:.2f}" / group
    stream = dest / "stream.json"
    immutable(dest / "protocol.json", dict(group=group, roster=roster, config=config, **setup))

    def cleanup():
        for item in dest.glob("samples-*.pkl.gz"):
            item.unlink()

    if stream.is_file():
        prior = read(stream)
        assert list(prior["roster"]) == list(roster) and prior["sealed_hits"] == guard.sealed_hits == 0
        assert prior["result"]["episodes"] == len(roster) and prior["config"] == config
        cleanup()
        return prior["result"]

    tau = config["tau_0"]
    human, success, trace = [], [], []
    k = 0
    model.set_arm("Base")
    model.set_arm("C", seed("diag-init", "C", group))
    assert model.bypass and model.monitor_stride == 5 and all(l.merge_enabled for l in model.adapters.values())
    anchors = pv._anchors()
    for idx, row in enumerate(roster):
        guard.check(row)
        pv.check(row)
        assert guard.sealed_hits == 0
        event = dict(group=group, beta=config["beta"], episode=idx + 1, total=len(roster))
        progress("timely_dev_deployment", **event)
        pending = dest / f"deployed-{idx:03d}.json"
        samples = dest / f"samples-{idx:03d}.pkl.gz"
        shadowfile = dest / f"shadow-{idx:03d}.json"
        committed = dest / f"stream-{idx:03d}.json"
        prior = read(committed) if committed.is_file() else None
        if pending.is_file():
            rec = read(pending)
            pv._check_record(rec, row)
            h, s = sample_data(dest, samples, rec)
        else:
            assert prior is None and not shadowfile.exists()
            rec, h, s = deploy(model, row, bridge, tau, config)
            pv._check_record(rec, row)
            if h or s:
                store_payload(samples, (h, s))
                rec.update(data=samples.name, samples_sha256=file_sha(samples))
            write(pending, rec)
        assert rec["threshold_before"] == tau and rec["threshold_after"] == next_threshold(tau, rec["timing_feedback"], config)
        assert (len(h), len(s)) == (rec["human_samples"], rec["success_samples"])
        if shadowfile.is_file():
            shadow = read(shadowfile)
        else:
            if rec["called"]:
                progress("timely_dev_autonomous_counterfactual", **event)
                shadow = autonomous_shadow(model, row, bridge, tau, rec["first_alarm"])
            else:
                shadow = dict(instance=row, first_crossing=None, success=rec["success"], steps=rec["steps"],
                              sealed_hits=rec["sealed_hits"], source="uncalled autonomous deployment")
            write(shadowfile, shadow)
        assert shadow["instance"] == row and shadow["sealed_hits"] == guard.sealed_hits == 0
        assert shadow["first_crossing"] == rec["first_alarm"]
        tau = rec["threshold_after"]
        human.extend(h)
        success.extend(s)
        update = None
        if rec["effective_update"]:
            k += 1
            progress("timely_dev_update", actual_k=k, **event)
            update = train_update(model, human, success, anchors, [], arm="C", group=group, k=k, recipe=1,
                                  replay_micro=prior["update"]["student_forward_batch"] if prior else None)
            update["weights_sha256"] = pv._weights_digest(model)
        record = dict(**rec, autonomous_shadow=shadow, update=update)
        if prior is not None:
            if ({k:v for k,v in prior.items() if k != "update"} != {k:v for k,v in record.items() if k != "update"}
                    or bool(prior["update"]) != bool(update)
                    or (update and prior["update"]["weights_sha256"] != update["weights_sha256"])):
                raise ValueError("Timely dev replay diverged")
        else:
            write(committed, record)
        trace.append(trace_entry(rec, shadow, idx))
        progress("timely_dev_episode_committed", first_alarm=rec["first_alarm"], tau=tau, **event)
    result = summarize(trace)
    assert guard.sealed_hits == 0 and result["failed_episode_raises"] == 0
    write(stream, dict(config=config, roster=roster, sealed_hits=guard.sealed_hits, result=result))
    cleanup()
    progress("timely_dev_stream_committed", group=group, beta=config["beta"], calls=result["calls"])
    return result


def score(groups, beta):
    sums = {k:sum(g[k] for g in groups.values()) for k in
            ("autonomous_failed", "autonomous_healthy", "false_negatives", "false_positives", "proxy_steps")}
    if min(sums["autonomous_failed"], sums["autonomous_healthy"]) == 0:
        return None
    return ((sums["false_negatives"]/sums["autonomous_failed"] + sums["false_positives"]/sums["autonomous_healthy"])/2,
            groups["camera_view311"]["first_call_episode"], sums["proxy_steps"], beta)


def main():
    from .dev_runtime import configure, progress
    guard = configure()
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.baselines.phase2b_paths import OUT as archive
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from guard_adapt.v3.inventory_v3 import write
    from guard_adapt.v3.merged_lora import MergedPolicy
    from . import timelydagger_fair

    assert guard.sealed_hits == 0
    target = DEV / "timelydagger_fair_lock.json"
    if target.is_file():
        load_lock(target)
        return
    calibration = read(archive / "b1_timelydagger.json")
    assert calibration["sealed_hits"] == 0 and calibration["k"] == 226
    assert calibration["online_score"] == "smooth3" and calibration["smoothing"] == 3
    assert calibration["calibration"]["smooth3"]["threshold"] == TAU_0
    bridge = Bridge.load()
    assert len(bridge.basis) == 226
    rosters = {g:pv.plans()[g]["stream"] for g in GROUPS}
    for rows in rosters.values():
        assert len(rows) == 25
        for r in rows:
            guard.check(r)
            pv.check(r)
    setup = dict(bridge_sha256=file_sha(archive / "bridge_pca.npz"), method_sha256=file_sha(timelydagger_fair.__file__),
                 driver_sha256=file_sha(__file__), arm="C", bypass=True, recipe=1, seed=0)
    selection = ("Eligible when camera_view311 alarms following a missed failure and noise40_moka alarms, with zero "
                 "threshold increases after a failed deployment. Minimize pooled paired balanced error, then camera "
                 "first-call episode, then proxy steps, then beta.")
    controls = {g:legacy_evidence(g, roster, guard) for g,roster in rosters.items()}
    assert controls["camera_view311"]["calls"] == 0 and controls["noise40_moka"]["successes"] == 0
    immutable(DEV / "timely" / "grid.json", dict(rosters=rosters, configs=[rules(b) for b in BETAS],
                                                 selection=selection, **setup))
    model = MergedPolicy()
    candidates = {}
    eligible = []
    for beta in BETAS:
        config = rules(beta)
        groups = {group:run_stream(model, rosters[group], group, config, bridge, guard, setup) for group in GROUPS}
        cam, noise = (groups[g] for g in GROUPS)
        missed_before_first = any(r["timing_reason"] == "missed_failure" for r in
                                  cam["trace"][:cam["first_call_episode"] - 1]) if cam["calls"] else False
        rank = score(groups, beta) if missed_before_first and noise["calls"] and not noise["failed_episode_raises"] else None
        candidates[str(beta)] = dict(groups=groups, rank=rank, eligible=rank is not None)
        if rank is not None:
            eligible.append((rank, beta))
    model.set_arm("Base")
    assert guard.sealed_hits == 0
    report = dict(status="PASS" if eligible else "FAIL", selection=selection, candidates=candidates,
                  historical_phase2b=controls, sealed_hits=guard.sealed_hits, **setup)
    write(DEV / "timelydagger_fair_dev_report.json", report)
    if not eligible:
        raise RuntimeError("No admissible beta on the two dev rosters. See timelydagger_fair_dev_report.json")
    _, winner = min(eligible)
    report.update(config=rules(winner), selected_dev=candidates[str(winner)]["groups"])
    immutable(target, report)
    load_lock(target)
    progress("timely_dev_lock", beta=winner, sealed_hits=guard.sealed_hits)


if __name__ == "__main__":
    main()
