"""Locked deployment with paired budget evaluations, recoverable training and full billing."""
import gzip
import io
import pickle
from ..runtime import OUT,DEV,read,write,digest
from ..seal import registered
from .simulator import mode
from ..runner.engine import evaluate
from .observations import PolicyTrace
from ..registration import METHODS
from ..frozen.adaptation import admit,bill,train
from ..frozen.adaptation_v42 import FeedbackV42,admit_v42
from ..frozen.deployment import deploy
from guard_adapt.v3.phase3_fair import timelydagger_fair as fair


def payload(p,value):
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode="wb",mtime=0) as f:
        pickle.dump(value,f,protocol=pickle.HIGHEST_PROTOCOL)
    write(p,buf.getvalue())


def lite(rr):
    return [dict(instance_id=r["instance_id"],seed=r["seed"],success=r["success"],steps=r["steps"]) for r in rr]


def paired(base,obs):
    from guard_adapt.v3.monitor_v3 import mcnemar
    assert [(r["instance_id"],r["seed"]) for r in base]==[(r["instance_id"],r["seed"]) for r in obs]
    return mcnemar([r["success"] for r in base],[r["success"] for r in obs])


def run(model,bridge,anchors,base,p,g,s,method):
    import numpy as np
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3.paired_v3 import _weights_digest
    gate=registered()
    f=p["folds"][g];low=f["kind"] in ("light","background")
    targets=[5] if low else [5,10]
    roster=list(f["stream"])
    if s:
        roster=[roster[i] for i in np.random.default_rng(seed("stream-order",g,s)).permutation(len(roster))]
    scope=g if not s else f"{g}/stream_seed={s}"
    init=seed("diag-init","C",scope)
    folder=OUT/"streams"/method/g/f"seed-{s}"
    final=folder/"stream.json"
    def clean():
        for pattern in ("samples-*.pkl.gz",".samples-*.tmp"):
            for file in folder.glob(pattern):file.unlink()
    if final.exists():
        clean()
        return read(final)
    assert method in METHODS
    lock=read(DEV/"guardadapt_v4_dev_lock.json")
    configs=lock["frozen_configuration"]["modes"]
    policy,aci,pv=configs[{"v3.1":"dd_ratio60-dynamic","TimelyDAgger-Fair":"Timely-dynamic","Elapsed-ArmC":"Elapsed-dynamic","v4.2":"v4.2"}[method]]
    cfg=lock["monitor_calibration"] if method=="v4.2" else read(DEV/"b0_scan_calibration.json")
    controller=FeedbackV42(cfg[policy]["reference"],.15,.015) if aci else None
    tau=fair.TAU_0 if policy=="Timely" else cfg[policy]["tau"]
    write(folder/"protocol.json",dict(group=g,method=method,stream_seed=s,init_seed=init,roster=roster,targets=targets,
          policy=policy,aci=aci,pv=pv,vs="original"),once=True)
    model.set_arm("Base");model.set_arm("C",init)
    assert model.bypass and model.monitor_stride==5 and all(l.merge_enabled for l in model.adapters.values())
    k=streak=0
    weights=_weights_digest(model)
    human=[];autonomous=[];records=[];cells={}
    def checkpoint(target):
        meta=dict(actual_k=k,weights_sha256=weights)
        write(folder/f"actual-{k}/weights.json",meta,once=True)
        costs=bill(records)
        path=folder/f"k{target}/cell.json"
        if path.exists():
            c=read(path)
            assert c["bill"]==costs and c["weights_sha256"]==weights and c["actual_k"]==k
            return c
        cohorts={}
        for side,rows in (("main",f["main"]),("clean",p["clean"])):
            base_rows=base[g if side=="main" else "clean"]
            obs=lite(evaluate(model,folder/f"actual-{k}"/side,rows)) if k else lite(base_rows)
            test=paired(base_rows,obs)
            cohorts[side]=dict(episodes=obs,sr=sum(r["success"] for r in obs)/len(obs),vs_base=test)
        shifted=cohorts["main"]["vs_base"]
        net=shifted["gained"]-shifted["lost"]
        c=dict(group=g,seed=s,method=method,target=target,actual_k=k,weights_sha256=weights,bill=costs,
               cohorts=cohorts,net_ood_episodes=net,rohe=net/costs["human_steps"] if costs["human_steps"] else None,
               rejected_steps=sum(r["human_steps"] for r in records if r["admission"]=="no_progress"),sealed_hits=gate.sealed_hits)
        write(path,c,once=True)
        return c
    for i,row in enumerate(roster):
        gate.require(row,"deploy")
        staged=folder/f"deployed-{i:03d}.json";data=folder/f"samples-{i:03d}.pkl.gz";end=folder/f"stream-{i:03d}.json"
        prior=read(end) if end.exists() else None
        if staged.is_file():
            rec=read(staged)
            if "samples_sha256" in rec:
                assert digest(data)==rec["samples_sha256"]
                with gzip.open(data,"rb") as fp:h,a=pickle.load(fp)
            else:h,a=[],[]
        else:
            assert prior is None
            with mode("deploy"):
                capture=folder/f"initial-call-{i:03d}.json"
                raw_samples=folder/f"samples-shadow-{i:03d}.pkl.gz"
                if low and raw_samples.is_file():
                    # The whole primary result is one fsynced transaction, including billing.
                    # Recover it even if the process died before publishing the JSON descriptor.
                    if capture.is_file() and digest(raw_samples) != read(capture)["sample_sha256"]:
                        raise RuntimeError("Primary raw sample attachment checksum changed")
                    with gzip.open(raw_samples, "rb") as fp:
                        saved, h, a = pickle.load(fp)
                    assert saved["weight_sha256"] == weights and saved["threshold"] == tau
                    rec, prefix = saved["record"], saved["prefix"]
                    assert rec["instance"] == row and rec["called"]
                else:
                    if capture.exists():
                        raise RuntimeError("Missing raw samples for unfinished primary call")
                    observer = PolicyTrace(model) if low else model
                    rec, h, a = deploy(observer, row, policy, "dynamic", tau, cfg, bridge)
                    if low and rec["called"]:
                        prefix = observer.frames[:rec["first_alarm"]//5+1]
                        saved = dict(record=rec, weight_sha256=weights, threshold=tau, prefix=prefix)
                        payload(raw_samples, (saved, h, a))
                if low and rec["called"]:
                    initial = dict(saved, bill=bill([rec]), sample_sha256=digest(raw_samples),
                                   raw_samples=dict(path=raw_samples.name, bytes=raw_samples.stat().st_size,
                                                    human_count=len(h), success_count=len(a),
                                                    retention="Lossless primary attachment in this stream directory until stream.json commits"))
                    write(capture, initial, once=True)
                    capture_hash = digest(capture)
                    shadow_path = folder/f"shadow-{i:03d}.json"
                    if shadow_path.is_file():
                        receipt = read(shadow_path)
                        assert receipt["initial_call_sha256"] == capture_hash and receipt["weight_sha256"] == weights
                        shadow = receipt["record"]
                        assert shadow["instance"] == row
                    else:
                        observer = PolicyTrace(model)
                        shadow = deploy(observer, row, policy, "dynamic", tau, cfg, bridge, shadow=True)
                        shadow_prefix = observer.frames[:len(prefix)]
                        primary_alarm, shadow_alarm = rec["first_alarm"], shadow["first_alarm"]
                        receipt = dict(record=shadow, prefix=shadow_prefix, weight_sha256=weights,
                                       initial_call_sha256=capture_hash, primary_first_alarm=primary_alarm,
                                       shadow_first_alarm=shadow_alarm, shadow_success=shadow["success"],
                                       first_alarm_delta=None if shadow_alarm is None else shadow_alarm-primary_alarm,
                                       matched=primary_alarm == shadow_alarm and prefix == shadow_prefix)
                        write(shadow_path, receipt, once=True)
                    rec["shadow_success"] = shadow["success"]
                elif low:
                    rec["shadow_success"] = rec["success"]
            rec["threshold_before"]=tau
            rec["eligible_samples_before_pv"]=len(h)
            if pv:
                h,streak,label=admit_v42(rec,h,streak,k)
            else:
                h,streak,label=admit(rec,h,streak,False)
            rec.update(admission=label,streak_after=streak,at_update_cap=k>=max(targets),prior_effective_updates=k)
            if k>=max(targets):h,a=[],[]
            rec.update(human_samples=len(h),success_samples=len(a))
            if h or a:
                payload(data,(h,a));rec["samples_sha256"]=digest(data)
            write(staged,rec,once=True)
        assert rec["instance"]==row and rec["threshold_before"]==tau and rec["prior_effective_updates"]==k
        assert (rec["human_samples"],rec["success_samples"])==(len(h),len(a))
        gate.require(row,"train")
        human.extend(h);autonomous.extend(a);streak=rec["streak_after"]
        if controller:
            rec["alpha_before"]=controller.alpha
            rec["feedback_bit"]=controller.finish(rec["called"],rec["success"],rec["timing_reason"])
            rec["alpha_after"]=controller.alpha;tau=controller.threshold()
        elif policy=="Timely":
            tau=fair.next_threshold(tau,rec["timing_feedback"],fair.rules(.01))
        rec["threshold_after"]=tau;rec["update"]=None
        if h:
            k+=1
            batch=prior["update"]["student_forward_batch"] if prior else None
            stats=train(model,human,autonomous,anchors,scope,k,"original",batch)
            weights=_weights_digest(model)
            rec["update"]=dict(stats,weights_sha256=weights)
        if prior is not None:
            if h:assert prior["update"]["weights_sha256"]==weights
            assert prior["threshold_after"]==tau
        else:write(end,rec,once=True)
        records.append(prior or rec)
        if not low and h and k in targets:cells[str(k)]=checkpoint(k)
        if not low and k==10:break
    for target in targets:
        if str(target) not in cells:cells[str(target)]=checkpoint(target)
    if low:assert len(records)==15
    if method=="v4.2" and g==p["fold_order"][0] and s==0:
        import torch
        rep=model.export_adapters()
        assert all(x.device.type=="cpu" and x.dtype==torch.bfloat16 for pair in rep["layers"].values() for x in pair)
        payload(OUT/"representative.bf16.pkl",rep)
    summary=dict(method=method,group=g,seed=s,actual_k=k,weights_sha256=weights,cells=cells,bill=bill(records),
                 healthy=sum(r.get("shadow_success",False) for r in records),
                 false_calls=sum(r["called"] and r.get("shadow_success",False) for r in records),sealed_hits=gate.sealed_hits)
    assert gate.sealed_hits==0
    write(final,summary,once=True)
    clean()
    print("stream committed",method,g,s,k,summary["bill"],flush=True)
    return summary
