"""Replay archive only. No live interface and no training requests."""
import fcntl
import json

import numpy as np
import cv2
import support
import interepisode as online
from base import ROOT, need, write_json
from b2pool import WORK, read, lines


def examples():
    o=ROOT/"outputs"
    u=o/"ood_pairs_U03_1342_20261214/session_20261214_175651_307919"
    a=o/"ood_pairs_A6_1342_20261214"
    for key,steps in [("trial_02_P08_U03",[150,250,300,400]),("trial_03_P05_U03",[200,300,400]),
                      ("trial_04_P05_Base",[250])]:
        for step in steps:
            yield "misaligned" if "Base" in key else "stall", u/key, step
    for key in ["trial_01_P08_Base","trial_04_P05_Base","trial_05_P01_Base"]:
        ep,=a.glob("session_*/"+key)
        for step in (0,20,40,60):
            yield "approach", ep, step
    ep=o/"handoff_frozen_1342_20261214/session_20261214_164113_112072/trial_P01"
    for step in [100,95]:
        yield "onset",ep,step
    post=[r["step"] for r in lines(ep/"trajectory.jsonl") if r["phase"]=="post"]
    for step in (50,150,250,350):
        yield "post",ep,post[step]
    clean=o/"clean_pairs_r2_ep08_20261214_122540/clean_ep03_20261214_122835"
    for step in (0,80,150,260,380,480):
        yield "clean",clean,step


def evaluate(client):
    results=[]
    before=client.health()
    for group,ep,step in examples():
        rows=lines(ep/"trajectory.jsonl")
        r=rows[step]
        need(r["step"]==step,"录像帧号有误")
        q=np.asarray(r["state"],np.float32)
        frames=[cv2.cvtColor(cv2.imread(str(ep/r[k])),cv2.COLOR_BGR2RGB) for k in ("front_frame","wrist_frame")]
        pred,_,_,_=client.infer(q,*frames,read(ep/"meta.json")["prompt"],use_monitor=False)
        item=dict(group=group,ep=str(ep),step=step,chunk=pred.tolist(),peak=float(pred[:,5].max()))
        if group=="onset":
            gt=np.array([a["safe_act"] for a in rows[step:step+20]])
            need(all(a["control_mode"]=="human" for a in rows[step:step+20]),"闭合参考中混有策略动作")
            item.update(grip_mae=float(abs(pred[:,5]-gt[:,5]).mean()),arm_mae=float(abs(pred[:,:5]-gt[:,:5]).mean()))
        results.append(item)
    need(client.health()["infer_count"]==before["infer_count"]+len(results),"推理计数不符")
    return results


def summarize(rows,base):
    stall=[r["peak"] for r in rows if r["group"]=="stall"]
    metrics=dict(stall_gt1900=sum(v>1900 for v in stall), stall_max_mean=float(np.mean(stall)),
                 misaligned_peak=next(r["peak"] for r in rows if r["group"]=="misaligned"))
    for k in ("grip_mae","arm_mae"):
        metrics[k]=float(np.mean([r[k] for r in rows if r["group"]=="onset"]))
    for g in ("clean","post","approach"):
        metrics[g+"_arm_drift"]=float(np.mean([abs(np.array(x["chunk"])[:,:5]-np.array(y["chunk"])[:,:5]).mean()
                                               for x,y in zip(rows,base) if x["group"]==g]))
    return metrics


if __name__=="__main__":
    with (ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        chain=online.status()
        need(chain,"无可验证模型")
        client=support.PolicyHTTPClient(support.DEFAULT_SERVER_URL)
        try:
            h=client.health()
            online.standby(h)
            client.expected_count=h["update_count"]
            base=evaluate(client)
            print("Base",summarize(base,base))
            with online.session(client,chain) as trainer:
                adapted=evaluate(client)
                trainer.confirm()
                print(trainer.current["model"],summarize(adapted,base))
            write_json(WORK/f'probe_{chain[-1]["model"]}.json',dict(
                base=summarize(base,base),candidate=summarize(adapted,base),
                checkpoint=chain[-1]["sha256"],base_rows=base,candidate_rows=adapted))
        finally:
            client.close()
