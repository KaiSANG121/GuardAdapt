"""Commit each deployment and each paired holdout episode before spending the next budget."""
import gzip
import hashlib
import pickle
from statistics import mean
import numpy as np

from .runtime import OUT, ROOT, V3, configure, disk, progress, read, write
from .adaptation import Feedback, admit, bill, train
from .deployment import deploy
from guard_adapt.v3.phase3_fair import timelydagger_fair as fair


def immutable(path,value):
    if path.exists():
        if read(path)!=value:
            raise RuntimeError(f"Changed experiment protocol at {path}")
    else:
        write(path,value)


def plans():
    folds=read(ROOT/"outputs/guard_adapt_diag_e/schedules_e.json")
    for spec in read(V3/"overnight_p1_p2a/sanity/schedule.json"):
        folds[spec["group"]]=spec["fold"]
    guard=configure()
    for fold in folds.values():
        for key in ("main","stream","clean"):
            for row in fold.get(key,[]):
                guard.check(row)
                guard.assert_open("libero_10/"+row["task"],row["init_index"])
        def keys(rows):
            return {(r["variant_id"],r["init_index"]) for r in rows}
        assert keys(fold["main"]).isdisjoint(keys(fold["stream"]))
    return folds


def outcomes(records):
    return [dict(instance_id=r["instance_id"],seed=r["instance"]["seed"],success=r["success"]) for r in records]


def evaluate_holdout(model, folder, roster, state=None):
    from .fast_eval import evaluate
    return evaluate(model, folder, roster, state)


def base_evidence(model,group,fold):
    from guard_adapt.v3 import paired_v3 as pv, paired_eval as pe
    path=OUT/"base"/group/"base.json"
    if path.exists():
        return read(path)
    if group.startswith("sanity_"):
        model.set_arm("Base")
        result={"main":outcomes(evaluate_holdout(model,path.parent/"main",fold["main"]))}
    else:
        # Historical observations carry complete identity, seed and pre-open seal checks.
        files=pv._hist_eval_paths(group,"Base",0)
        result={key:outcomes(pe.ordered_history(p,fold[key])) for key,p in zip(("main","clean"),files,strict=True)}
    write(path,result)
    return result


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stream(model,bridge,cfg,anchors,group,fold,seed_id,method,policy,rule="dynamic",aci=False,pv=False,vs="original",report_progress=progress):
    guard=configure()
    if method.startswith("v4.1"):
        if vs != "original":
            raise ValueError("v4.1 requires the original Arm C + VelAnc schedule")
        gate = read(OUT/"b0_eguard_cpu.json")
        if gate["status"] != "PASS" or not gate["phase_b_released"]:
            raise RuntimeError("Phase A has not released v4.1 deployment")
    is_v42 = method.startswith("v4.2")
    feedback_type = Feedback
    if is_v42:
        from .adaptation_v42 import FeedbackV42, admit_v42
        gate = read(OUT/"b0_v42_cpu.json")
        if vs != "original" or not aci or gate["status"] != "PASS" or not gate["phase_b_released"]:
            raise RuntimeError("v4.2 requires original schedule, online feedback and passing Phase A")
        feedback_type = FeedbackV42
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3 import paired_v3
    from guard_adapt.v3.baselines.online import store_payload
    from guard_adapt.v3.monitor_v3 import mcnemar
    folder=OUT/"streams"/method/group/f"seed-{seed_id}"
    def clean():
        for pattern in ("samples-*.pkl.gz",".samples-*.pkl.gz.*.tmp"):
            for sample in folder.glob(pattern):
                sample.unlink()
    final=folder/"stream.json"
    targets=[5] if group.startswith("sanity_") else [5,10]
    roster=list(fold["stream"])
    scope=group if not seed_id else f"{group}/stream_seed={seed_id}"
    if seed_id:
        indices=np.random.default_rng(seed("stream-order",group,seed_id)).permutation(len(roster))
        roster=[roster[i] for i in indices]
    if is_v42:
        calibration_file = "b0_v42_calibration.json"
    elif policy in ("E1", "E2", "E3", "dd_only"):
        calibration_file = "b0_eguard_calibration.json"
    elif policy in ("M1", "M2", "M3"):
        calibration_file = "b0_scan_calibration.json"
    else:
        calibration_file = "b0_calibration.json"
    protocol=dict(group=group,seed=seed_id,policy=policy,rule=rule,aci=aci,pv=pv,vs=vs,
                  init_seed=seed("diag-init","C",scope),targets=targets,roster=roster,
                  evaluation={k:v for k,v in fold.items() if k in ("main","clean")},
                  calibration_sha256=hashfile(OUT/calibration_file))
    immutable(folder/"protocol.json",protocol)
    if final.exists():
        clean()
        return read(final)
    base=base_evidence(model,group,fold)
    if method=="dd_ratio60-dynamic" and seed_id and not group.startswith("sanity_"):
        from .prior_baselines import lookup
        previous=lookup(group,seed_id,fold,base)
        if previous is not None:
            for label,value in previous["cells"].items():
                immutable(folder/f"k{label}"/"cell.json",value)
            immutable(final,previous)
            return previous
        raise RuntimeError(f"Expected the committed dd_ratio60 archive for {group}/seed-{seed_id}")
    model.set_arm("Base")
    model.set_arm("C",protocol["init_seed"])
    assert model.bypass and model.monitor_stride==5 and all(l.merge_enabled for l in model.adapters.values())
    n_params=sum(p.numel() for l in model.adapters.values() for p in (l.a,l.b))
    assert 9_430_000<n_params<9_450_000
    controller=feedback_type(cfg[policy]["reference"],.15,.015) if aci else None
    tau=fair.TAU_0 if policy=="Timely" else cfg[policy]["tau"]
    h_all,s_all,ledger=[],[],[]
    k=streak=0
    cells={}
    def holdout(target):
        path=folder/f"k{target}/cell.json"
        if path.exists():
            value=read(path)
            assert value["actual_k"]==k and value["bill"]==bill(ledger)
            return value
        cohorts={}
        for side,ref in base.items():
            obs=outcomes(evaluate_holdout(model,folder/f"actual-{k}"/side,fold[side],report_progress)) if k else ref
            assert [(r["instance_id"],r["seed"]) for r in ref]==[(r["instance_id"],r["seed"]) for r in obs]
            paired=mcnemar([r["success"] for r in ref],[r["success"] for r in obs])
            cohorts[side]=dict(episodes=obs,sr=mean(r["success"] for r in obs),vs_base=paired,
                               base_sr=mean(r["success"] for r in ref))
        costs=bill(ledger)
        pair=cohorts["main"]["vs_base"]
        gains=pair["gained"]-pair["lost"]
        calls=[r for r in ledger if r["called"]]
        sanity=[r for r in ledger if r.get("shadow_success")]
        value=dict(group=group,method=method,seed=seed_id,target=target,actual_k=k,status="PASS" if k==target else "STREAM_EXHAUSTED",
                   pv_rejected_human_steps=sum(r["human_steps"] for r in ledger if r["admission"]=="no_progress"),
                   fallback_human_steps=sum(r["human_steps"] for r in ledger if r["admission"]=="cold_start_fallback"),
                   bill=costs,net_ood_episodes=gains,rohe=gains/costs["human_steps"] if costs["human_steps"] else None,
                   mean_first_alarm=mean(r["first_alarm"] for r in calls) if calls else None,
                   mean_rescue_steps=costs["human_steps"]/len(calls) if calls else None,
                   success_given_call=mean(r["success"] for r in calls) if calls else None,
                   calls_per_deployment=len(calls)/len(ledger),healthy_shadow=len(sanity),
                   false_calls=sum(r["called"] for r in sanity),cohorts=cohorts,sealed_hits=guard.sealed_hits)
        write(path,value)
        return value
    for index,row in enumerate(roster):
        guard.check(row)
        report_progress("deployment",method=method,group=group,seed=seed_id,episode=index+1,k=k)
        start=folder/f"deployed-{index:03d}.json"
        data=folder/f"samples-{index:03d}.pkl.gz"
        end=folder/f"stream-{index:03d}.json"
        prior=read(end) if end.exists() else None
        if start.exists():
            rec=read(start)
            if "samples_sha256" in rec:
                assert hashfile(data)==rec["samples_sha256"]
                with gzip.open(data,"rb") as f:
                    h,s=pickle.load(f)
            else:
                h,s=[],[]
        else:
            assert prior is None
            rec,h,s=deploy(model,row,policy,rule,tau,cfg,bridge)
            if group.startswith("sanity_"):
                if rec["called"]:
                    shadow=deploy(model,row,policy,rule,tau,cfg,bridge,shadow=True)
                    assert shadow["first_alarm"]==rec["first_alarm"]
                    rec["shadow_success"]=shadow["success"]
                else:
                    rec["shadow_success"]=rec["success"]
            rec["rescue_frames_captured"]=rec["human_steps"]
            rec["eligible_samples_before_pv"]=len(h)
            if is_v42 and pv:
                h,streak,rec["admission"]=admit_v42(rec,h,streak,k)
            else:
                h,streak,rec["admission"]=admit(rec,h,streak,pv)
            rec.update(effective_update=bool(h),streak_after=streak,threshold_before=tau,human_samples=len(h),success_samples=len(s))
            if h or s:
                store_payload(data,(h,s))
                rec["samples_sha256"]=hashfile(data)
            write(start,rec)
        assert rec["instance"]==row and rec["threshold_before"]==tau and rec["human_samples"]==len(h) and rec["success_samples"]==len(s)
        streak=rec["streak_after"]
        h_all.extend(h)
        s_all.extend(s)
        if controller:
            rec["alpha_before"]=controller.alpha
            rec["feedback_bit"]=controller.finish(rec["called"],rec["success"],rec["timing_reason"])
            tau=controller.threshold()
            rec["alpha_after"]=controller.alpha
        elif policy=="Timely":
            tau=fair.next_threshold(tau,rec["timing_feedback"],fair.rules(.01))
        rec["threshold_after"]=tau
        rec["update"]=None
        if h:
            k+=1
            replay=prior["update"]["student_forward_batch"] if prior else None
            stats=train(model,h_all,s_all,anchors,scope,k,vs,replay)
            rec["update"]=dict(stats,weights_sha256=paired_v3._weights_digest(model))
            if prior:
                assert rec["update"]["weights_sha256"]==prior["update"]["weights_sha256"]
        if not prior:
            write(end,rec)
        ledger.append(prior or rec)
        if h and k in targets:
            cells[str(k)]=holdout(k)
        if k==max(targets):
            break
    for target in targets:
        if target>k:
            cells[str(target)]=holdout(target)
    value=dict(group=group,method=method,seed=seed_id,trainable_adapter_parameters=n_params,actual_k=k,cells=cells,bill=bill(ledger),sealed_hits=guard.sealed_hits)
    assert guard.sealed_hits==0
    if method in ("v4.1", "v4.2") and group=="camera_view311" and seed_id==2:
        import torch
        state=model.export_adapters()
        assert all(t.device.type=="cpu" and t.dtype==torch.bfloat16 for pair in state["layers"].values() for t in pair)
        store_payload(OUT/"representative.bf16.pkl",state)
    write(final,value)
    clean()
    report_progress("stream_committed",method=method,group=group,seed=seed_id,k=k,**bill(ledger))
    return value
