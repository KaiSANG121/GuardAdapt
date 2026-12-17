"""Reconstruct the registered cohorts from durable episode receipts before rendering tables."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from .archive import FAIR, MANIFEST, digest_file, verify_manifest
from guard_adapt.v3.phase3.phase3_seal import OUT, V3, Phase3Seal, key, read, write
from guard_adapt.v3.phase3.statistics import monitoring, paired, sr

METHODS = ["CleanReplay-12.5%", "Arm D", "FlowDAgger-Fair", "TimelyDAgger-Fair", "Elapsed-ArmC"]
RUNS = [("Base",0), *(("GuardAdapt",s) for s in (0,1,2)), *((m,0) for m in METHODS)]
DEV = V3 / "phase3_fair_dev"


def admission(p, frozen, manifest):
    from guard_adapt.v3.phase3.verify import verify
    assert verify(p, frozen, require_complete=False) == manifest["stage0"]["archive_verify"]
    assert len(frozen) == len(p["original"] + p["extra"]) == 505
    assert p["targets"] == [5,10] and p["monitor_locks"]["elapsed_threshold"] == 337.
    receipt = read(FAIR / "continuation_receipt.json")
    assert receipt["protocol_sha256"] == digest_file(OUT/"phase3_protocol.json")
    assert receipt["archive_manifest_sha256"] == digest_file(MANIFEST)
    assert receipt["flow_dev_lock_sha256"] == digest_file(DEV/"flowdagger_fair_lock.json")
    assert receipt["timely_dev_lock_sha256"] == digest_file(DEV/"timelydagger_fair_lock.json")
    for filename, expected_digest in receipt["implementation_sha256"].items():
        assert digest_file(Path(__file__).with_name(filename)) == expected_digest
    assert receipt["methods"] == METHODS and receipt["targets"] == [5,10] and receipt["stream_seed"] == 0
    state = read(FAIR/"state.json")
    assert state["event"] == "stage2_complete" and state["main_done"] == 50
    for root in (OUT, FAIR, DEV):
        assert not (root/"seal_denials.jsonl").exists() or (root/"seal_denials.jsonl").stat().st_size == 0
    for path in [*FAIR.glob("failure-*.json"), *FAIR.glob("*.log"), *DEV.glob("*.log")]:
        assert "LeakageError:" not in path.read_text(errors="replace"), path
    assert not list(DEV.rglob("samples-*.pkl.gz"))
    return receipt


def precision(path):
    import pickle
    import torch
    with path.open("rb") as f:
        state = pickle.load(f)
    tensors = list(state.values()) if path.name.startswith("head-") else [v for vs in state["layers"].values() for v in vs]
    assert tensors and all(t.device.type == "cpu" and t.dtype == torch.bfloat16 for t in tensors), path
    return digest_file(path)


def verify_feedback(r, config):
    """Reconstruct the seven-axis decision from the stored first-takeover evidence."""
    if not r["called"]:
        assert r["timing_evidence"] == {}
        expected = (0,"autonomous_success") if r["success"] else (1,"missed_failure")
    else:
        e = r["timing_evidence"]
        assert e["n"] == min(5,r["human_steps"]) and len(e["axis_mae"]) == 7
        assert min(e["axis_mae"]) >= 0 and e["expert_motion"] >= 0
        assert e["bridge_score"] == r["pre_takeover_bridge_scores"][-1][1]
        stalled = r["first_alarm"] >= config["stall_min_step"] and e["stall_fraction"] >= config["stall_fraction"]
        assert e["stalled"] == stalled
        dot, divergence = e["previous_expert_dot"], max(e["axis_mae"])
        if dot is not None and dot < config["reversal_dot"]:
            expected = (1,"direction_reversal")
        elif divergence >= config["disagreement_max_axis_mae"]:
            expected = (1,"seven_axis_divergence")
        elif stalled or r["late_fragment"]:
            expected = (1,"stalled" if stalled else "late_takeover")
        elif r["success"] and divergence < config["agreement_max_axis_mae"] and e["expert_motion"] > config["minimum_expert_motion"]:
            expected = (-1,"moving_agreement")
        else:
            expected = (0,"inconclusive")
    assert (r["timing_feedback"],r["timing_reason"]) == expected


def verify_new(p, base, gate, path, flow, timely):
    from .timelydagger_fair import next_threshold
    s = read(path)
    method, variant, seed = s["method"], s["variant_id"], s["stream_seed"]
    folder = path.parent
    assert (method, variant.split("/")[1], "seed-0") == folder.relative_to(FAIR/"main").parts
    assert method in METHODS and seed == 0 and s["targets"] == [5,10]
    fold = p["folds"][variant]
    assert fold["kind"] in ("camera","noise")
    finals, deployed = sorted(folder.glob("stream-*.json")), sorted(folder.glob("deployed-*.json"))
    assert len(finals) == len(deployed) == s["n_stream"] <= len(fold["stream"])
    k = calls = steps = 0
    seconds = peak = 0.
    tau = timely["tau_0"]
    counters = {}
    for i, (f,d) in enumerate(zip(finals, deployed, strict=True)):
        r, pending = read(f), read(d)
        row = fold["stream"][i]
        assert f.name == f"stream-{i:03d}.json" and d.name == f"deployed-{i:03d}.json"
        gate.require(row, "deploy")
        gate.require(row, "train")
        assert {a:b for a,b in r.items() if a != "update"} == pending, d
        assert r["instance"] == row and r["pair_seed"] == row["seed"]
        assert r["instance_id"] == f"{row['variant_id']}#init={row['init_index']}"
        assert r["sealed_hits"] == 0 and r["called"] == (r["first_alarm"] is not None)
        assert r["effective_update"] == bool(r["human_samples"]) == bool(r["update"])
        assert 0 <= r["human_steps"] <= 120
        if method == "Elapsed-ArmC":
            assert r["first_alarm"] == (340 if r["steps"] > 340 else None)
        if method == "TimelyDAgger-Fair":
            assert r["threshold_before"] == tau
            readings = r["pre_takeover_bridge_scores"]
            expected_ticks = (list(range(0,r["first_alarm"]+1,5)) if r["called"] else
                              list(range(0,r["steps"],5)))
            assert [t for t,score in readings] == expected_ticks
            assert next((t for t,score in readings if score > tau), None) == r["first_alarm"]
            verify_feedback(r,timely)
            tau = next_threshold(tau, r["timing_feedback"], timely)
            assert tau == r["threshold_after"]
        steps += r["human_steps"]
        calls += int(r["called"])
        if r["effective_update"]:
            u = r["update"]
            k += 1
            assert len(u["weights_sha256"]) == 64
            if method == "FlowDAgger-Fair":
                assert all(u[a] == b for a,b in flow.items()) and u["batch"] == 32
                assert u["trainable_backbone_parameters"] == 0
            else:
                assert u["steps"] == 40 and u["samples_per_step"] == 16 and u["recipe"] == 1
                assert u["lr"] == (.0002 if k <= 5 else .0001)
                assert u["clean_replay_per_step"] == (2 if method == METHODS[0] else 0)
                assert u["anchor_per_step"] == (0 if method == METHODS[0] else 4)
                assert u["arm"] == ("D" if method == "Arm D" else "C")
                assert u["method"] == ("CleanReplay-12.5%" if method == METHODS[0] else "VelAnc")
            seconds += u["seconds"]
            peak = max(peak, u["peak_bytes"]/2**30)
            if k in s["targets"]:
                counters[k] = (i+1, calls, steps, seconds, peak, tau)
    assert k == s["actual_k"] and calls == s["calls"]
    assert k == 10 or len(finals) == len(fold["stream"])
    if k == 10:
        assert counters[10][0] == len(finals)
    assert len(s["cells"]) == 2 and {f.parent.name for f in folder.glob("k*/cell.json")} == {"k5","k10"}
    for target,c in zip([5,10],s["cells"],strict=True):
        assert c == read(folder/f"k{target}/cell.json")
        assert (c["method"],c["stream_seed"],c["variant_id"],c["kind"]) == (method,0,variant,fold["kind"])
        assert c["target_k"] == target and c["actual_k"] == min(k,target)
        assert c["status"] == ("PASS" if k >= target else "STREAM_EXHAUSTED")
        n,cl,st,sec,peak_gib,at_tau = counters.get(target,(len(finals),calls,steps,seconds,peak,tau))
        assert (c["n_stream"],c["calls"],c["human_steps"],c["update_seconds"],c["peak_training_GiB"]) == (n,cl,st,sec,peak_gib)
        if method == "TimelyDAgger-Fair":
            assert c["gate_threshold"] == at_tau
        if method == "Elapsed-ArmC":
            assert c["gate_threshold"] == 337.
        if method not in ("Elapsed-ArmC","TimelyDAgger-Fair"):
            assert c["gate_threshold"] == p["monitor_locks"]["dd_threshold"]
        for side,rows in (("main",fold["main"]),("clean",p["clean"])):
            ref = [base[key(row)] for row in rows]
            cohort = c[side]
            if c["actual_k"]:
                stage = folder/f"actual-{c['actual_k']}"/side
                assert stage == FAIR/cohort["evidence"]
                files = sorted(stage.glob("episode-*.json"))
                assert [f.name for f in files] == [f"episode-{i:03d}.json" for i in range(len(rows))]
                actual = [read(f) for f in files]
            else:
                assert cohort["evidence"] == "frozen"
                actual = ref
            for r,row,e in zip(actual,rows,cohort["episodes"],strict=True):
                gate.require(row, "evaluate")
                assert r["instance"] == row and row["seed"] == r["pair_seed"] == base[key(row)]["pair_seed"]
                assert e == {j:r[j] for j in ("instance_id","pair_seed","success")}
                assert r["sealed_hits"] == 0
                assert r["t"] == list(range(0,r["steps"],5))
                assert len(r["t"]) == len(r["dd"]) == len(r["bridge"])
            assert sr(actual) == cohort["sr"] and paired(actual,ref) == cohort["vs_base"]
    return s


def verify_checkpoint(c, ledger, p, base):
    """Recompute cost and paired effects from the prefix that produced this checkpoint."""
    prefix = ledger[:c["n_stream"]]
    assert len(prefix) == c["n_stream"]
    updates = [r["update"] for r in prefix if r["effective_update"]]
    steps = sum(r["human_steps"] for r in prefix)
    assert c["actual_k"] == len(updates) and c["calls"] == sum(r["called"] for r in prefix)
    assert c["human_steps"] == steps and c["update_seconds"] == sum(u["seconds"] for u in updates)
    assert c["peak_training_GiB"] == max((u["peak_bytes"] for u in updates),default=0)/2**30
    assert c["peak_evaluation_GiB"] >= 0
    for side, rows in (("main",p["folds"][c["variant_id"]]["main"]),("clean",p["clean"])):
        ref = [base[key(row)] for row in rows]
        outcomes = c[side]["episodes"]
        assert [(r["instance_id"],r["pair_seed"]) for r in outcomes] == [(r["instance_id"],r["pair_seed"]) for r in ref]
        assert c[side]["sr"] == sr(outcomes) and c[side]["vs_base"] == paired(outcomes,ref)
    delta = c["main"]["vs_base"]["gained"] - c["main"]["vs_base"]["lost"]
    assert c["rohe"] == (delta/steps if steps else None)


def analyze(p, frozen):
    base = {key(r["instance"]):r for r in frozen}
    variants = [v for v,f in p["folds"].items() if f["kind"] in ("camera","noise")]
    flow = read(DEV/"flowdagger_fair_lock.json")["locked_configuration"]
    timely = read(DEV/"timelydagger_fair_lock.json")["config"]
    gate = Phase3Seal(p)
    paths = sorted((OUT/"main/GuardAdapt").glob("*/*/stream.json"))
    new = sorted((FAIR/"main").glob("*/*/*/stream.json"))
    assert len(paths) == 30 and len(new) == 50
    assert len(list((FAIR/"main").glob("*/*/*/*/cell.json"))) == 100
    assert not any(next(r.rglob("samples-*.pkl.gz"),None) for r in (FAIR/"main",OUT/"sanity",OUT/"main/GuardAdapt"))
    cells, ledgers, archives = {}, {}, {}
    for path in paths + new:
        s = verify_new(p,base,gate,path,flow,timely) if path in new else read(path)
        m,v,seed = s["method"],s["variant_id"],s["stream_seed"]
        ledgers[m,seed,v] = [read(f) for f in sorted(path.parent.glob("stream-*.json"))]
        for c in s["cells"]:
            verify_checkpoint(c,ledgers[m,seed,v],p,base)
            ck = m,seed,c["target_k"],v
            assert ck not in cells
            cells[ck] = c
        kind = "head" if m == "FlowDAgger-Fair" else "adapter"
        expected = {f"{kind}-{c['actual_k']}.pkl" for c in s["cells"] if c["actual_k"]}
        assert {f.name for f in path.parent.glob("*.pkl")} == expected
        for name in expected:
            f = path.parent/name
            archives[str(f.relative_to(V3))] = precision(f)
    assert set(cells) == {(m,s,k,v) for m,s in RUNS if m != "Base" for k in (5,10) for v in variants}
    def ref(v,side):
        return [base[key(r)] for r in (p["clean"] if side=="clean" else p["folds"][v]["main"])]
    def outcomes(m,s,k,v,side="main"):
        return ref(v,side) if m=="Base" else cells[m,s,k,v][side]["episodes"]
    groups = {"all":variants, **{f:[v for v in variants if p["folds"][v]["kind"]==f] for f in ("camera","noise")},
              "degraded":[v for v in variants if sr(ref(v,"main"))["value"] < .80]}
    by_variant, table1, multiseed, comparisons, clock = [],[],[],[],[]
    def aggregate(m,s,k,vs):
        ood = [r for v in vs for r in outcomes(m,s,k,v)]
        baseline = [r for v in vs for r in ref(v,"main")]
        cs = [] if m=="Base" else [cells[m,s,k,v] for v in vs]
        matched = paired(ood,baseline)
        steps = sum(c["human_steps"] for c in cs)
        clean_rates = [sr(outcomes(m,s,k,v,"clean"))["value"] for v in vs]
        return dict(method=m,seed=s,k=k,ood_sr=sr(ood),vs_base=matched,clean_macro_sr=mean(clean_rates) if vs else None,
                    calls=sum(c["calls"] for c in cs),proxy_steps=steps,
                    rohe=(matched["gained"]-matched["lost"])/steps if steps else None,
                    update_seconds=sum(c["update_seconds"] for c in cs),
                    peak_training_GiB=max((c["peak_training_GiB"] for c in cs),default=None),
                    peak_evaluation_GiB=max((c["peak_evaluation_GiB"] for c in cs),default=None),
                    exhausted=sum(c["status"]=="STREAM_EXHAUSTED" for c in cs))
    for k in (5,10):
        for m,s in RUNS:
            for v in variants:
                rs = outcomes(m,s,k,v,"clean")
                by_variant.append(dict(**aggregate(m,s,k,[v]),variant_id=v,family=p["folds"][v]["kind"],
                      base_sr=sr(ref(v,"main")),clean_sr=sr(rs),clean_vs_base=paired(rs,ref(v,"clean")),
                      actual_k=0 if m=="Base" else cells[m,s,k,v]["actual_k"]))
            for family,vs in groups.items():
                table1.append(dict(**aggregate(m,s,k,vs),family=family))
        for family,vs in groups.items():
            ga=[r for r in table1 if r["family"]==family and r["k"]==k and r["method"]=="GuardAdapt"]
            osr,csr=[r["ood_sr"]["value"] for r in ga],[r["clean_macro_sr"] for r in ga]
            multiseed.append(dict(k=k,family=family,ood_mean=mean(osr) if vs else None,ood_sd=stdev(osr) if vs else None,
                                  clean_mean=mean(csr) if vs else None,clean_sd=stdev(csr) if vs else None))
            for a,b in combinations(["Base","GuardAdapt",*METHODS],2):
                def merged(method):
                    return [r for v in vs for r in outcomes(method,0,k,v)]
                comparisons.append(dict(family=family,k=k,seed=0,method=b,reference=a,paired=paired(merged(b),merged(a))))
        for v in variants:
            ms=("GuardAdapt","Elapsed-ArmC")
            rows = {m:ledgers[m,0,v][:cells[m,0,k,v]["n_stream"]] for m in ms}
            common = min(map(len,rows.values()))
            joint = []
            for j,(a,b) in enumerate(zip(rows[ms[0]][:common],rows[ms[1]][:common],strict=True)):
                assert a["instance"]==b["instance"]==p["folds"][v]["stream"][j]
                if a["called"] and b["called"]:
                    joint.append(j)
            for m in ms:
                called = [r for r in rows[m] if r["called"]]
                c = cells[m,0,k,v]
                clock.append(dict(method=m,variant_id=v,k=k,seed=0,calls=len(called),n_stream=len(rows[m]),
                    mean_first_alarm=mean(r["first_alarm"] for r in called) if called else None,
                    mean_rescue_steps=mean(r["human_steps"] for r in called) if called else None,
                    rescued_after_call=sum(r["success"] for r in called),ood_sr=c["main"]["sr"],rohe=c["rohe"],
                    common_deployments=common,common_calls=len(joint),common_rescued=sum(rows[m][j]["success"] for j in joint),
                    alarms=[{"instance_id":r["instance_id"],"pair_seed":r["instance"]["seed"],"first_alarm":r["first_alarm"],
                             "rescue_steps":r["human_steps"],"release_reason":r["release_reason"],"success":r["success"]} for r in called]))
    return dict(table1=table1,multiseed=multiseed,by_variant=by_variant,comparisons=comparisons,
                clock_comparison=clock,degraded_variants=groups["degraded"],adapter_sha256=archives,
                cells=[cells[k] for k in sorted(cells)])


def low_shift_report(p, frozen):
    """Read either archived sanity schema and derive every displayed measure from paired evidence."""
    block = read(OUT/"p3_2_sanity_sealed.json")
    assert (block["n"],block["seed"],block["k_cap"]) == (60,0,5)
    registry = {key(r["instance"]):r for r in frozen}
    scenes = {}
    for stream in block["streams"]:
        c, = stream["cells"]
        variant = c["variant_id"]
        folder = OUT/"sanity"/variant.split("/")[1]/"seed-0"
        assert stream == read(folder/"stream.json") and c == read(folder/"k5/cell.json")
        assert c["kind"] in ("light","background") and c["method"] == "GuardAdapt"
        assert c["target_k"] == 5 and c["stream_seed"] == 0 and variant not in scenes
        ledger = [read(f) for f in sorted(folder.glob("stream-*.json"))]
        verify_checkpoint(c,ledger,p,registry)
        sides = {}
        for side,field,roster in (("shift","main",p["folds"][variant]["main"]),("clean","clean",p["clean"])):
            ref = [registry[key(row)] for row in roster]
            cohort = c[field]
            h_fpr = monitoring(ref,p,("dd",))["dd"]["full"]["h_fpr"]
            sides[side] = dict(base_sr=sr(ref),arm_c_sr=cohort["sr"],paired=cohort["vs_base"],
                               base_h_fpr=h_fpr,arm_c_h_fpr=cohort["monitors"]["dd"]["full"]["h_fpr"])
        scenes[variant] = dict(**sides,deployed=c["n_stream"],calls=c["calls"],
                               help_rate=c["calls"]/c["n_stream"],proxy_steps=c["human_steps"],
                               actual_k=c["actual_k"],status=c["status"],holdout_source=c["main"]["evidence"])
    assert set(scenes) == {v for v,f in p["folds"].items() if f["kind"] in ("light","background")}
    assessment = {}
    for side in ("shift","clean"):
        lower = [v for v,scene in scenes.items() if scene[side]["arm_c_sr"]["count"] < scene[side]["base_sr"]["count"]]
        data = [scene[side] for scene in scenes.values()]
        assessment[side] = dict(sr_nondegrading_in_every_scene=not lower,scenes_with_lower_sr=lower,
                                gained_pairs=sum(d["paired"]["gained"] for d in data),
                                lost_pairs=sum(d["paired"]["lost"] for d in data),
                                base_successes=sum(d["base_sr"]["count"] for d in data),
                                arm_c_successes=sum(d["arm_c_sr"]["count"] for d in data),
                                denominator=sum(d["arm_c_sr"]["n"] for d in data))
    calls = sum(s["calls"] for s in scenes.values())
    n = sum(s["deployed"] for s in scenes.values())
    assessment.update(calls=calls,deployed=n,help_rate=calls/n,proxy_steps=sum(s["proxy_steps"] for s in scenes.values()))
    if "paired_by_scene" in block:
        assert block["paired_by_scene"] == scenes
    if "safety_assessment" in block:
        prior = block["safety_assessment"]
        assert all(prior[name] == value for name,value in assessment.items())
        assessment = dict(prior)
    return dict(block,paired_by_scene=scenes,safety_assessment=assessment)


def main():
    from .display_fair import render
    from .simulator_fair import guard_writes
    guard_writes()
    m = verify_manifest()
    p = read(OUT/"phase3_protocol.json")
    frozen = [read(f) for f in sorted((OUT/"frozen").glob("episode-*.json"))]
    receipt = admission(p,frozen,m)
    metrics = analyze(p,frozen)
    low = low_shift_report(p,frozen)
    frozen_audit = read(OUT/"p3_1_frozen_sealed_audit.json")
    minimum = min(m["stage0"]["archive_verify"]["min_sampled_free_GB"],read(FAIR/"disk_samples.json")["min_free_GB"],
                  read(DEV/"progress.json")["min_free_GB"])
    for root in (DEV,FAIR):
        if (root/"resource_samples.json").is_file():
            minimum = min(minimum,read(root/"resource_samples.json")["min_free_GB"])
    assert minimum > 150
    audit = dict(main_streams=80,main_checkpoints=len(metrics["cells"]),sanity_streams=len(low["streams"]),
                 paired_holdout_outcomes=sum(c[s]["sr"]["n"] for c in metrics["cells"] for s in ("main","clean")) +
                    sum(c[s]["sr"]["n"] for stream in low["streams"] for c in stream["cells"] for s in ("main","clean")),
                 unexpected_leakage_errors=0,min_free_GB=minimum,protected_files=m["file_count"],temporary_samples=0,
                 adapter_archives=len(metrics["adapter_sha256"]))
    assert audit["paired_holdout_outcomes"]==160*46+4*45 and len(low["paired_by_scene"])==4
    metrics.update(status="COMPLETE",audit=audit,continuation=receipt,table2=frozen_audit,table3=low,
                   flow_dev_probe=read(DEV/"flow_probe/flow_probe_report.json"),
                   flow_dev=read(DEV/"flowdagger_fair_lock.json"),timely_dev=read(DEV/"timelydagger_fair_lock.json"))
    tex,markdown = render(metrics)
    write(FAIR/"paper_tables_fair.tex",tex.encode())
    write(FAIR/"PHASE3_SEALED_FAIR_SUMMARY.md",markdown.encode())
    write(FAIR/"phase3_sealed_fair_metrics.json",metrics)
    assert verify_manifest()["file_count"] == audit["protected_files"]
    deliverables = ("paper_tables_fair.tex","PHASE3_SEALED_FAIR_SUMMARY.md","phase3_sealed_fair_metrics.json")
    write(FAIR/"stage3_acceptance.json",dict(status="PASS", **audit,
          protected_sha256_differences=0, outputs_sha256={n:digest_file(FAIR/n) for n in deliverables}))
    write(FAIR/"PROGRESS.md",("# GuardAdapt Phase 3 Fair\n\nStage 3 完成。80 条主表流、160 个检查点、"
          "4 条低偏移流已通过配对和存档校验。\n").encode())
    print(audit,flush=True)


if __name__ == "__main__":
    main()
