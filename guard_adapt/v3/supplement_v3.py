"""Replay committed v3 autonomous holdouts using only publicly recorded monitor inputs."""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path
from statistics import median

from guard_adapt.v3 import monitor_v3 as mon


def channels(t, p, proprio, stride, beta):
    """Use physical 30/60-environment-step windows at the requested replan cadence."""
    if stride not in (5, 10) or not 0 < beta < 1:
        raise ValueError("Invalid monitor cadence or EMA beta")
    history = deque(maxlen=30 // stride + 1)
    stuck = deque(maxlen=60 // stride)
    out = []
    ema = high = 0.
    for step, prob, state in zip(t, p, proprio, strict=True):
        if step % stride:
            continue
        if step != len(out)*stride or not 0 <= prob <= 1 or len(state)!=8 or not all(math.isfinite(v) for v in state):
            raise ValueError("Invalid public monitor trace")
        ema = prob if step==0 else beta*prob + (1-beta)*ema
        high = max(high, ema)
        xyz = state[:3]
        dist = math.dist(xyz,history[-1][1]) if history else 0.
        history.append((ema,xyz,dist))
        flag = False
        if len(history)==history.maxlen:
            old, origin, _ = history[0]
            net = math.dist(xyz,origin)
            travel = sum(v[2] for j,v in enumerate(history) if j>0)
            flag = ema-old <= .02 and (net < .03 or travel / (net+.01) > 2.5)
        stuck.append(flag)
        ratio = sum(stuck)/stuck.maxlen if step>=60 else 0.
        out.append((step, high-ema, ratio))
    return out


def _risk_table(series, cfg):
    return [(t,max(mon.midcdf(d,cfg["d_reference"]),mon.midcdf(s,cfg["s_reference"]))) for t,d,s in series]


def _movement(rows, original, candidate, tau):
    counts = {s:{key:0 for key in ("same","earlier","later","missed","new","neither")}
              for s in ("failed","healthy")}
    differences = {k:[] for k in counts}
    for ep, a, b in zip(rows, original, candidate):
        cohort = "healthy" if ep["success"] else "failed"
        old = next((t for t,v in a if v>tau),None)
        new = next((t for t,v in b if v>tau),None)
        if old is None and new is None:
            key = "neither"
        elif old is None:
            key = "new"
        elif new is None:
            key = "missed"
        else:
            key = "same" if old==new else "earlier" if new<old else "later"
            differences[cohort].append(new-old)
        counts[cohort][key] += 1
    return {k:dict(v, median_delay_among_joint_triggers=median(differences[k]) if differences[k] else None)
            for k,v in counts.items()}


def summarize(rows, cfg):
    # Validate actual recorded channels and outcomes before scoring any alternative.
    central = mon.audit_cell(rows,cfg)
    if central["trace_count"]!=len(rows):
        raise ValueError("Missing committed per-replan evidence")
    old, sampled, rebuilt, fixed_beta = [], [], [], []
    max_dd, max_ratio = 0., 0.
    for e in rows:
        tr = e["monitor_trace"]
        five = channels(tr["t"],tr["p"],tr["proprio"],5,.3)
        max_dd = max(max_dd, max(abs(d-y) for (_,d,_),y in zip(five,tr["ema_dd"],strict=True)))
        max_ratio = max(max_ratio, max(abs(s-y) for (_,_,s),y in zip(five,tr["ratio60"],strict=True)))
        frozen = _risk_table(five,cfg)
        if max(x[1] for x in frozen)!=e["risk_peak"] or next((t for t,v in frozen if v>cfg["threshold"]),None)!=e["first_alarm"]:
            raise ValueError("Public-input CPU replay drifted from deployed monitor")
        old.append(frozen)
        sampled.append([x for x in frozen if x[0]%10==0])
        for beta, collection in ((1-(1-.3)**2,rebuilt),(.3,fixed_beta)):
            collection.append(_risk_table(channels(tr["t"],tr["p"],tr["proprio"],10,beta),cfg))
    if max_dd>1e-12 or max_ratio>1e-12:
        raise ValueError(f"Five-step channel drift: {max_dd}, {max_ratio}")
    tau=cfg["threshold"]
    movement=_movement(rows,old,sampled,tau)
    violations=sum(v[k] for v in movement.values() for k in ("earlier","new"))
    if violations or any(max(p for _,p in b)>max(p for _,p in a) for a,b in zip(old,sampled)):
        raise ValueError("Subsampled trace produced an impossible earlier crossing or larger peak")
    central.update(max_abs_5step_channel_drift={"ema_dd":max_dd,"ratio60":max_ratio},
                   clock_preserving_beta10=1-(1-.3)**2,
                   marginal_monotonicity={"earlier_or_new":violations,"max_peak_increase":0,"trigger_movements":movement})
    def score(tables):
        s=mon._point_metrics(rows,[max(v for t,v in ts) for ts in tables],cfg,tables)
        return {"metrics":s,"paired_vs_five":mon._paired_operating_points(central["discrete_stride5"],s,rows),
                "static_trigger_movements":_movement(rows,old,tables,tau)}
    central["rebuilt_stride10"]=score(rebuilt)
    central["rebuilt_stride10_fixed_beta"]=score(fixed_beta)
    return central


def _load(folder, roster, guard):
    for r in roster:
        guard.check(r)
        guard.assert_open("libero_10/"+r["task"],r["init_index"])
    ids = [f"{r['variant_id']}#init={r['init_index']}" for r in roster]
    if len(set(ids))!=len(ids) or len(ids)!=20:
        raise ValueError("Supplement requires the fixed 20 unique holdouts")
    paths=[folder/f"episode-{i:03d}.json" for i in range(len(ids))]
    if any(not p.is_file() for p in paths):
        raise ValueError(f"Committed cell has incomplete episode files: {folder}")
    digest=hashlib.sha256()
    rows=[]
    for path, expected, key in zip(paths,roster,ids):
        data=path.read_bytes()
        digest.update(hashlib.sha256(data).digest())
        r=json.loads(data)
        if r["instance"]!=expected or r["instance_id"]!=key or r["sealed_hits"]!=0:
            raise ValueError(f"Holdout key, seed or seal mismatch: {path}")
        rows.append(r)
    return rows,digest.hexdigest()


def run(out, progress=None):
    from guard_adapt.v3.inventory_v3 import ROOT, write
    from guard_adapt.v3.seal_v3 import SealV3
    out=Path(out)
    destination=out/"part2_supplement_new_traces.json"
    guard=SealV3.from_disk()
    if guard.sealed_hits:
        raise RuntimeError("Live seal denial in production")
    cb=(ROOT/"outputs/guard_adapt_gate0/gate0a_v2_calibration.json").read_bytes()
    locked=json.loads(cb)
    cfg=locked["configs"]["dd_ratio60@0.15"]
    if len(locked["calibration_ids"])!=69 or len(cfg["risk_reference"])!=69:
        raise ValueError("Incorrect calibration population")
    schedules=(ROOT/"outputs/guard_adapt_diag_e/schedules_e.json").read_bytes()
    plans=json.loads(schedules)
    provenance={name:hashlib.sha256(data).hexdigest() for name,data in
                (("calibration",cb),("schedule",schedules),("method",Path(__file__).read_bytes()),
                 ("reference_implementation",Path(mon.__file__).read_bytes()))}
    previous=json.loads(destination.read_bytes()) if destination.is_file() else {}
    complete=previous.get("cells",{}) if previous.get("sha256")==provenance else {}
    result=dict(status="RUNNING",sha256=provenance,cells=complete,calibration_n=69,
                source="本次 v3 新采集的无接管、非封存留出，与 Part 2 历史审计分别报告。",
                cadence="五步公共输入复算须逐局复现已存风险及报警；十步重算只读取保留点的 p 和 8 维本体状态。30 步位移查三个十步间隔，60 步停滞占比查六个十步间隔。主分析令 EMA β10=1−(1−0.3)^2=0.51 保持物理时间常数，敏感性分析固定每次更新 β=0.3。两者均沿用冻结的五步校准参考及阈值。",gpu_used=False)
    sources={}
    for marker in sorted((out/"cells").glob("*/*/k*/cell.json")):
        c=json.loads(marker.read_bytes())
        group=c.get("group")
        if group not in mon.GROUPS or c.get("status")!="PASS":
            continue
        for cohort in ("main","clean"):
            p=Path(c[cohort+"_path"]).resolve()
            if p.is_relative_to((out/"cells").resolve()) and p.is_dir():
                key=str(p.relative_to(out))
                sources[key]=(group,c["label"],c["k"],cohort,p)
    for key,(group,label,k,cohort,p) in sources.items():
        rows,digest=_load(p,plans[group][cohort],guard)
        if key in complete and complete[key]["episodes_sha256"]==digest:
            continue
        record=summarize(rows,cfg)
        record.update(group=group,label=label,k=k,cohort=cohort,episodes_sha256=digest,
                      episode_ids=[r["instance_id"] for r in rows],source=str(p))
        complete[key]=record
        result["sealed_hits"]=guard.sealed_hits
        if result["sealed_hits"]:
            raise RuntimeError("Seal gate rejected a source")
        write(destination,result)
        if progress:
            progress("part2_new_trace_audit",source=key,complete=len(complete),total=len(sources))
    if set(complete)!=set(sources):
        raise ValueError("Archived supplementary source set changed")
    groups={c["group"] for c in complete.values() if c["cohort"]=="main"}
    result.update(status="PASS" if groups==set(mon.GROUPS) else "WARN",sealed_hits=guard.sealed_hits,
                  groups=sorted(groups),missing_groups=sorted(set(mon.GROUPS)-groups),
                  unique_cohorts=len(complete),episode_records=sum(c["n"] for c in complete.values()))
    if result["sealed_hits"]:
        raise RuntimeError("Seal gate rejected production access")
    write(destination,result)
    return result
