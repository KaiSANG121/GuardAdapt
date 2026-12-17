"""Deploy, intervene, update and evaluate with transactional per-episode receipts."""
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import gc
import gzip
import hashlib
import io
import json
import os
import pickle
import shutil
import time
import numpy as np

from .phase2b_paths import OUT, HISTORY, ROOT, atomic, write
from .timelydagger_pca import Bridge, FeedbackThreshold, operating_points, read
from guard_adapt.v3 import paired_v3 as pv, paired_eval as pe, seal_v3
from guard_adapt import diag_rollout, gate0a_v2, runtime
from guard_adapt.screen_shifts_and_probe import stable_seed
from guard_adapt.pilot_data import ident, seed

BLOCKFILE = dict(b1="b1_timelydagger", b2="b2_flowdagger", b3="b3_robometer", b4="b4_multiseed")

def progress(event, **details):
    guard=seal_v3.install()
    assert guard.sealed_hits==0 and shutil.disk_usage(OUT).free > 150e9
    write(OUT/"online_status.json",dict(epoch=time.time(),pid=os.getpid(),event=event,details=details,sealed_hits=0))
    text=["# GuardAdapt v3.1 Phase 2B","", "B0 已通过。", ""]
    for b, name in BLOCKFILE.items():
        p=OUT/(name+".json")
        if p.exists():
            data=read(p)
            text.append(f"{b.upper()} · {data.get('status','RUNNING')} · {len(data.get('cells',{}))} 个新增留出评测点")
    text.extend(["",f"{time.strftime('%F %T %Z')} · {event}", "",json.dumps(details,ensure_ascii=False)])
    atomic(OUT/"PROGRESS_B_SUMMARY.md",("\n".join(text)+"\n").encode())
    print(event,details,flush=True)


@lru_cache(maxsize=1)
def seed0():
    folds=pv.plans()
    archive=read(HISTORY/"part4_paired_matrix.json")
    assert archive["selected_recipe"]==1
    cells={}
    for c in archive["cells"]:
        if c.get("label") != "C-tuned" or c["arm"]!="C":
            continue
        assert c["status"]=="PASS" and c["sealed_hits"]==0
        key=(c["group"],c["k"])
        assert key not in cells
        for cohort in ("main","clean"):
            actual=c[cohort]["episodes"]
            assert [(r["instance_id"],r["seed"]) for r in actual]==[(ident(r),r["seed"]) for r in folds[key[0]][cohort]]
        cells[key]=c
    assert len(cells)==8
    return cells


class Scores:
    def __init__(self,kind,bridge=None,worker=None):
        self.kind=kind
        self.bridge=Bridge(bridge.mean,bridge.basis) if bridge is not None else None
        self.worker=worker
        if worker is not None:
            self.reward=worker.new_episode()

    def get(self,obs,z):
        if self.kind=="b1":
            raw,sm=self.bridge.step(z)
            return dict(raw=raw,score=sm)
        if self.kind=="b3":
            return self.reward.score(obs)
        return {}


def deploy(model,row,kind,bridge,worker,tau):
    if kind not in ("b1","b3"):
        return diag_rollout.deploy(model,row,noisy=False)
    scores=Scores(kind,bridge,worker)
    readings={}
    initial={}
    class Capture:
        def predict(self,obs,seed):
            actions,z=model.predict(obs,seed)
            readings.update(scores.get(obs,z))
            readings["previous"]=readings.get("chunk")
            readings["chunk"]=actions[:5].copy()
            return actions,z

        def predict_base(self,obs,seed):
            oracle,z=model.predict_base(obs,seed)
            if not initial:
                initial.update(proposed=readings["chunk"], previous=readings["previous"], oracle=oracle[:5].copy())
            return oracle,z
    original=gate0a_v2.FrozenMonitor
    class Gate(original):
        def update(self,t,p,state):
            r=super().update(t,p,state)
            r["alarm"]=readings["score"]>tau
            return r
    with patch.object(gate0a_v2,"FrozenMonitor",Gate):
        rec,h,s=diag_rollout.deploy(Capture(),row,noisy=False)
    if kind=="b1":
        sign=0
        if initial:
            n=min(5,rec["human_steps"])
            expert=initial["oracle"][:n,:3]
            prev=initial["previous"]
            # Fixed tolerances in normalized LIBERO translation command units.
            reversal=prev is not None and np.dot(prev[:n,:3].mean(0),expert.mean(0)) < -.01
            agreement=np.mean(np.abs(expert-initial["proposed"][:n,:3])) < .05
            sign=1 if reversal else -1 if agreement else 0
        fta=FeedbackThreshold(tau)
        fta.observe(sign)
        rec.update(timing_feedback=sign,threshold_before=tau,threshold_after=fta.value)
    return rec,h,s


def evaluate(model,folder,rows,kind,bridge,worker,tau):
    original=pe._TraceEpisode
    class Episode(original):
        def __init__(self,*a):
            super().__init__(*a)
            self.scorer=Scores(kind,bridge,worker)
            self.extra=[]
        def advance(self,args):
            (actions,z),lat=args
            start=time.perf_counter()
            values=self.scorer.get(self.obs,z)
            if values:
                self.extra.append(values)
            cost=(time.perf_counter()-start)*1000
            r=super().advance(((actions,z),lat+cost))
            if r is not None and self.extra:
                r["external_gate"]={k:[v[k] for v in self.extra] for k in self.extra[0]}
            return r
    with patch.object(pe,"_TraceEpisode",Episode),patch.object(pe,"OUT",OUT):
        records=pe.evaluate(model,folder,rows)
    summary=pe.summary(records)
    trows=[]
    cfg=gate0a_v2.selected_config()
    for r in records:
        tr=r["monitor_trace"]
        dd=gate0a_v2.risk({k:np.array(tr[k]) for k in ("ema_dd","ratio60")},cfg)
        trows.append(dict(t=tr["t"],steps=r["steps"],success=r["success"],dd=dd,
                          **r.get("external_gate",{})))
    summary["dd_ratio60"]=operating_points(trows,"dd",cfg["threshold"])
    if kind in ("b1","b3"):
        summary["gate"]=operating_points(trows,"score",tau)
        if kind=="b1":
            calibration=read(OUT/"b1_timelydagger.json")["calibration"]
            summary["fixed_trajectory_bridge"]={k:operating_points(trows,field,calibration[k]["threshold"])
                                               for k,field in (("raw","raw"),("smooth3","score"))}
    else:
        summary["gate"]=summary["dd_ratio60"]
    return summary


def store_payload(path,obj):
    buf=io.BytesIO()
    if path.suffix==".gz":
        with gzip.GzipFile(fileobj=buf,mode="wb",compresslevel=1) as f:
            pickle.dump(obj,f,protocol=5)
    else:
        pickle.dump(obj,buf,protocol=5)
    if shutil.disk_usage(OUT).free-buf.tell()<150e9:
        raise OSError("150 GB disk reserve would be crossed")
    atomic(path,buf.getbuffer())


def run_stream(model,block,group,stream_seed,targets=(5,10),worker=None):
    from guard_adapt.v3.train_v3 import train_update
    import torch
    from .sim_worker import configure
    configure()
    seal=seal_v3.install()
    arm="Flow" if block=="b2" else "C"
    ref=seed0()
    fold=pv.plans()[group]
    roster=fold["stream"][:]
    scope=group
    if stream_seed:
        scope=f"{group}/stream_seed={stream_seed}"
        order=np.random.default_rng(seed("stream-order",group,stream_seed)).permutation(len(roster))
        roster=[roster[i] for i in order]
    base=pv.historical(group,"Base",0)
    directory=OUT/"cells"/block/group/f"seed-{stream_seed}"
    protocol=dict(group=group,stream_seed=stream_seed,arm=arm,block=block,targets=list(targets),
                  roster=roster, main=fold["main"], clean=fold["clean"],init_seed=seed("diag-init","C",scope),
                  update_seed_scope=scope,recipe=1,monitor_stride=5)
    pv._immutable(directory/"protocol.json",protocol)
    def path(k):
        return directory/f"k{k}"/"cell.json"
    if all(path(k).is_file() for k in targets):
        return
    model.set_arm(arm,protocol["init_seed"])
    if arm=="C":
        assert model.monitor_stride==5 and all(l.merge_enabled for l in model.adapters.values())
    bridge=Bridge.load() if block=="b1" else None
    tau=read(OUT/"b1_timelydagger.json")["calibration"]["smooth3"]["threshold"] if bridge else worker.threshold if worker else None
    anchors=pv._anchors() if arm=="C" else []
    human,success,ledger=[],[],[]
    k=0
    def holdout(target, status):
        dest=path(target).parent
        progress("holdout",block=block,group=group,seed=stream_seed,target_k=target,actual_k=k)
        torch.cuda.reset_peak_memory_stats()
        results={c:evaluate(model,dest/c,fold[c],block,bridge,worker,tau) for c in ("main","clean")}
        details=[e["update"] for e in ledger if e["update"]]
        total=sum(e["human_steps"] for e in ledger)
        assert len(details)==k and seal.sealed_hits==0
        vb={c:pe.paired(results[c],base[c]) for c in results}
        cell=dict(**results,status=status,block=block,group=group,k=target,target_k=target,actual_k=k,stream_seed=stream_seed,arm=arm,
                  source="new live paired holdout",gate_threshold=tau,n_stream=len(ledger),human_steps=total,
                  human_calls=sum(e["called"] for e in ledger),effective_rescue_samples=len(human),
                  terminal_success_samples=len(success),update_details=details,
                  mean_update_seconds=mean(e["seconds"] for e in details) if details else None,
                  peak_training_GiB=max((e["peak_bytes"] for e in details),default=0)/2**30,
                  peak_evaluation_GiB=torch.cuda.max_memory_allocated()/2**30,
                  vs_base=vb,vs_arm_c={c:pe.paired(results[c],ref[group,target][c]) for c in results},
                  rohe_gain_per_human_step=vb["main"]["delta_successes"]/total if total else None,sealed_hits=0)
        cell["evaluated_model"]="Base" if k==0 else arm
        write(path(target),cell)
        publish(block)
        progress("cell_committed",block=block,group=group,seed=stream_seed,target_k=target,actual_k=k)

    for idx,row in enumerate(roster):
        pe.check(row)
        pending=directory/f"deployed-{idx:03d}.json"
        committed=directory/f"stream-{idx:03d}.json"
        if pending.exists():
            rec=read(pending)
            h,s=pv._load_data(directory,rec)
        else:
            progress("deployment",block=block,group=group,seed=stream_seed,episode=idx+1,k=k)
            rec,h,s=deploy(model,row,block,bridge,worker,tau)
            pv._check_record(rec,row)
            if h or s:
                name=f"samples-{idx:03d}.pkl.gz"
                store_payload(directory/name,(h,s))
                rec["data"]=name
            write(pending,rec)
        pv._check_record(rec,row)
        human.extend(h)
        success.extend(s)
        if block=="b1":
            assert rec["threshold_before"]==tau
            tau=rec["threshold_after"]
        rec["update"]=None
        prior=read(committed) if committed.exists() else None
        if rec["effective_update"]:
            k+=1
            if arm=="Flow":
                update=model.fit(human,success,seed("diag-update",scope,arm,k))
                digest=model.digest()
            else:
                micro=prior["update"]["student_forward_batch"] if prior else None
                update=train_update(model,human,success,anchors,[],arm=arm,group=scope,k=k,recipe=1,replay_micro=micro)
                digest=pv._weights_digest(model)
            update["weights_sha256"]=digest
            rec["update"]=update
            if prior:
                assert digest==prior["update"]["weights_sha256"],"resume training diverged"
            if k in targets and not prior:
                state=model.export_adapters() if arm=="C" else model.head.state_dict()
                if arm=="C":
                    assert all(t.dtype==torch.bfloat16 for pair in state["layers"].values() for t in pair)
                else:
                    state={name:t.detach().cpu() for name,t in state.items()}
                store_payload(directory/f"{'adapter' if arm=='C' else 'head'}-{k}.pkl",state)
        if not prior:
            write(committed,rec)
        ledger.append(prior or rec)
        if rec["effective_update"] and k in targets and not path(k).is_file():
            holdout(k, "PASS")
        if k==max(targets):
            break
    if k<max(targets):
        if block in ("b1","b3"):
            if k == 0:
                model.set_arm("Base")
            elif k not in targets:
                state=model.export_adapters()
                assert all(t.dtype==torch.bfloat16 for pair in state["layers"].values() for t in pair)
                store_payload(directory/f"adapter-{k}.pkl",state)
        for missing in targets:
            if missing<=k or path(missing).is_file():
                continue
            if block in ("b1","b3"):
                holdout(missing, "STREAM_EXHAUSTED")
            else:
                write(path(missing),dict(status="STREAM_EXHAUSTED",group=group,block=block,stream_seed=stream_seed,
                                         k=missing,actual_k=k,n_stream=len(ledger),human_steps=sum(e["human_steps"] for e in ledger),
                                         sealed_hits=seal.sealed_hits))
        publish(block)
        progress("stream_exhausted",block=block,group=group,seed=stream_seed,k=k)
    assert all(path(t).is_file() for t in targets)
    for item in ledger:
        if item.get("data"):
            (directory/item["data"]).unlink(missing_ok=True)


def publish(block):
    target=OUT/(BLOCKFILE[block]+".json")
    d=read(target) if target.exists() else {}
    cells={str(p.parent.relative_to(OUT/"cells"/block)):read(p) for p in sorted((OUT/"cells"/block).glob("*/*/k*/cell.json"))}
    if block=="b2":
        d["optional_cells"]={k:v for k,v in cells.items() if v["stream_seed"]!=0}
        cells={k:v for k,v in cells.items() if v["stream_seed"]==0}
    d["cells"]=cells
    d["sealed_hits"]=seal_v3.install().sealed_hits
    assert d["sealed_hits"]==0
    write(target,d)
