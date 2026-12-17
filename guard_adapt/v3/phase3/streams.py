import gzip
import pickle
from collections import Counter
from pathlib import Path
from .phase3_seal import OUT,sha,read,write,key
from .simulator import registration,mode
from .evaluate import evaluate
from .statistics import sr,paired,monitoring

def deploy(model,row,method,bridge,tau):
    registration().require(row,"deploy")
    from guard_adapt.v3.baselines.online import deploy as legacy
    with mode("deploy"):
        return legacy(model,row,"b1" if method=="TimelyDAgger" else "b4",bridge,None,tau)

def append_training(row,samples,human,success):
    registration().require(row,"train")
    h,s=samples
    human.extend(h)
    success.extend(s)

def clean_pools(model,include_clean):
    from guard_adapt.clean_pools import sample_provenance
    from guard_adapt.v3 import paired_v3 as pv
    from unittest.mock import patch
    for row in sample_provenance(100):
        registration().require(row,"anchor")
        if include_clean:
            registration().require(row,"clean_replay")
    with patch.object(pv,"OUT",OUT):
        return pv.pools(model,include_clean=include_clean)

def stream(model,p,base,bridge,method,v,stream_seed,targets,folder,progress):
    import numpy as np
    import torch
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.train_v3 import train_update
    from guard_adapt.v3.baselines.flowdagger_noise import FlowPolicy
    from guard_adapt.v3.merged_lora import MergedPolicy
    from guard_adapt.v3.baselines.online import store_payload
    fold=p["folds"][v]
    def clean_temp():
        for path in folder.glob("samples-*.pkl.gz"):
            path.unlink()
    if (folder/"stream.json").is_file():
        clean_temp()
        return
    roster=list(fold["stream"])
    scope=v if not stream_seed else f"{v}/stream_seed={stream_seed}"
    if stream_seed:
        idx=np.random.default_rng(seed("stream-order",v,stream_seed)).permutation(len(roster))
        roster=[roster[i] for i in idx]
    is_flow=method=="FlowDAgger"
    arm="Flow" if is_flow else "D" if method=="Arm D" else "C"
    model.set_arm("Base")
    model.__class__=FlowPolicy if is_flow else MergedPolicy
    model.set_arm(arm,seed("diag-init","C" if is_flow else arm,scope))
    if is_flow:
        model.locked=p["config"]["flow"]
    else:
        assert model.monitor_stride==5 and model.bypass==(arm=="C")
        if arm=="C":
            assert all(layer.merge_enabled for layer in model.adapters.values())
    anchors,clean=([],[]) if is_flow else clean_pools(model,method=="CleanReplay-12.5%")
    tau=p["monitor_locks"]["bridge_threshold"]
    ledger,human,success=[],[],[]
    k=0
    def holdout(target,status):
        path=folder/f"k{target}/cell.json"
        if path.exists():
            prior=read(path)
            assert prior["actual_k"]==k and prior["status"]==status
            return
        assessed=folder/f"actual-{k}"
        torch.cuda.reset_peak_memory_stats()
        cohorts={}
        for c,rows in (("main",fold["main"]),("clean",p["clean"])):
            ref=[base[key(row)] for row in rows]
            if k==0:
                rr=ref
            else:
                rr=evaluate(model,assessed/c,rows,bridge)
            marker=[dict(r,gate_tau=tau) for r in rr] if method=="TimelyDAgger" else rr
            active="active_bridge" if method=="TimelyDAgger" else "dd"
            cohorts[c]=dict(sr=sr(rr),vs_base=paired(rr,ref),monitors=monitoring(marker,p,(active,"dd") if active!="dd" else ("dd",)),
                evidence=str((assessed/c).relative_to(OUT)) if k else "frozen",
                episodes=[{j:r[j] for j in ("instance_id","pair_seed","success")} for r in rr])
        updates=[r["update"] for r in ledger if r["effective_update"]]
        total=sum(r["human_steps"] for r in ledger)
        pair=cohorts["main"]["vs_base"]
        write(path,dict(method=method,variant_id=v,kind=fold["kind"],stream_seed=stream_seed,target_k=target,
              actual_k=k,status=status,assessed_model=arm if k else "Base",n_stream=len(ledger),human_steps=total,
              calls=sum(r["called"] for r in ledger),update_seconds=sum(r["seconds"] for r in updates),
              peak_training_GiB=max((r["peak_bytes"] for r in updates),default=0)/2**30,
              peak_evaluation_GiB=torch.cuda.max_memory_allocated()/2**30,gate_threshold=tau if method=="TimelyDAgger" else p["monitor_locks"]["dd_threshold"],
              rohe=(pair["gained"]-pair["lost"])/total if total else None,**cohorts))
    def save_weights():
        path=folder/(f"head-{k}.pkl" if is_flow else f"adapter-{k}.pkl")
        if k==0 or path.exists():
            return
        state={name:t.detach().cpu() for name,t in model.head.state_dict().items()} if is_flow else model.export_adapters()
        if not is_flow:
            assert all(t.dtype==torch.bfloat16 for pair in state["layers"].values() for t in pair)
        store_payload(path,state)
    for idx,row in enumerate(roster):
        registration().require(row,"deploy")
        pending=folder/f"deployed-{idx:03d}.json"
        final=folder/f"stream-{idx:03d}.json"
        prior=read(final) if final.is_file() else None
        if pending.is_file():
            rec=read(pending)
            assert rec["instance"]==row
            if rec.get("data"):
                path=folder/f"samples-{idx:03d}.pkl.gz"
                assert rec["data"]==path.name and sha(path.read_bytes())==rec["samples_sha256"]
                with gzip.open(path,"rb") as f:
                    samples=pickle.load(f)
            else:
                samples=([],[])
        else:
            rec,h,s=deploy(model,row,method,bridge,tau)
            samples=(h,s)
            if h or s:
                path=folder/f"samples-{idx:03d}.pkl.gz"
                store_payload(path,samples)
                rec.update(data=path.name,samples_sha256=sha(path.read_bytes()))
            write(pending,rec)
        assert rec["instance"]==row and rec["human_samples"]==len(samples[0]) and rec["success_samples"]==len(samples[1])
        append_training(rec["instance"],samples,human,success)
        if method=="TimelyDAgger":
            assert rec["threshold_before"]==tau
            tau=rec["threshold_after"]
        rec["update"]=None
        if rec["effective_update"]:
            k+=1
            if is_flow:
                details=model.fit(human,success,seed("diag-update",scope,arm,k))
                digest=model.digest()
            else:
                details=train_update(model,human,success,anchors,clean,arm=arm,group=scope,k=k,recipe=1,
                       method="CleanReplay-12.5%" if method=="CleanReplay-12.5%" else "VelAnc",
                       replay_micro=prior["update"]["student_forward_batch"] if prior else None)
                digest=pv._weights_digest(model)
            rec["update"]=dict(details,weights_sha256=digest)
            if prior:
                assert prior["update"]["weights_sha256"]==digest,"Resume diverged from frozen checkpoint"
        if not prior:
            write(final,rec)
        ledger.append(prior or rec)
        if rec["effective_update"] and k in targets:
            save_weights()
            holdout(k,"PASS")
        if k==max(targets):
            break
    if k<max(targets):
        save_weights()
        for t in targets:
            if t>k:
                holdout(t,"STREAM_EXHAUSTED")
    cells=[read(folder/f"k{t}/cell.json") for t in targets]
    write(folder/"stream.json",dict(method=method,variant_id=v,stream_seed=stream_seed,targets=targets,actual_k=k,
          n_stream=len(ledger),calls=sum(r["called"] for r in ledger),cells=cells))
    clean_temp()
    model.set_arm("Base")
    model.__class__=MergedPolicy
    progress("stream_committed",method=method,variant=v,seed=stream_seed,actual_k=k)
