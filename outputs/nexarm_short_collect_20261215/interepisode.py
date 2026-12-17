"""Versioned B2 training and restoration. Never opens a serial port or camera."""
import datetime
import http.client
import json
import math
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

import base as b
import b2pool as pool
from b2pool import WORK, read
from base import ROOT, RESULT, need, verify, write_json
from quality import sha

ADAPTERS = ROOT/"checkpoints/nexarm_arm_c_adapters"
B2 = ADAPTERS/"diag_bal_B2_prehum_s45_aw15.pt"
B2_SHA = "4130444d3bab9b61ff0fe3d771e564ff11b994c6be47adca52b997265ab7a8d8"
RECORDS = WORK/"updates"
FIRST_STEPS = 45
NEXT_STEPS = 10


def name(version):
    return f"DayB2_{version:02d}"


def history():
    updates=[]
    for path in sorted(RECORDS.glob("v*")):
        need((path/"committed.json").is_file(), f"上次更新尚未核实，禁止重复提交。请检查 {path}")
        v=read(path/"committed.json")
        n=len(updates)+1
        prev=updates[-1] if updates else None
        need(path.name==f"v{n:02d}" and v["version"]==n and v["model"]==name(n)
             and v["parent"]==(prev["sha256"] if prev else None)
             and (not prev or v["episodes"][:-1]==prev["episodes"])
             and len(v["episodes"])==len(set(v["episodes"]))
             and Path(v["saved_path"]).parent==ADAPTERS, "局间更新链异常")
        verify(Path(v["saved_path"]), v["sha256"])
        updates.append(v)
    return updates


def status():
    chain=history()
    if chain:
        v=chain[-1]
        print(f'续跑模型 {v["model"]}，已用 {len(v["episodes"])} 条纠正，累计 {sum(x["steps"] for x in chain)} 步。')
        print("最新检查点", v["saved_path"])
    return chain


def post(api, body):
    # Each state-changing request gets a single attempt. A timeout is ambiguous.
    need(api in ("/adapt","/adapter/mode"), "接口异常")
    conn=http.client.HTTPConnection("127.0.0.1",8765,timeout=360)
    try:
        conn.request("POST",api,json.dumps(body).encode(),{"Content-Type":"application/json"})
        resp=conn.getresponse()
        data=json.loads(resp.read())
        need(resp.status==200 and data.get("status")=="ok", f"{api} 返回异常 {data}")
        return data
    finally:
        conn.close()


def standby(h):
    need(b.base(h) and h["merge_for_inference"] and h["velanc_pool_size"]==100
         and h["rescue_dirs_count"]==0 and h["update_count"] in (0,3,9,11),
         "启动前需要空闲 Base，回放池为空。现有状态不匹配，未改动。")
    if h["update_count"]==11:
        verify(B2,B2_SHA)


def verify_active(h, version, count):
    expected=dict(b.BASE_EXPECTED,adapter_enabled=True,adapters_merged=True,weight_mode="merged",
                  merge_for_inference=True,update_count=version,rescue_dirs_count=count,velanc_pool_size=100)
    diff=[k for k,v in expected.items() if h.get(k)!=v]
    need(not diff, f"局间模型、回放池或监控异常 {diff}")
    return h


def sample_plan(items, version, steps, newest):
    """Mirror the pinned /adapt sampler. Move the new slice only if it would be missed."""
    total=sum(item["windows"] for item in items)
    rng=np.random.default_rng(1234+version)
    indices=[]
    for _ in range(steps):
        indices.extend(rng.choice(total,size=pool.PARAMS["sup_count"],replace=total<pool.PARAMS["sup_count"]))
        rng.choice(100,size=pool.PARAMS["anchor_count"],replace=False)
    hits=np.bincount(indices,minlength=total)
    touched=int(np.count_nonzero(hits))
    new=next(i for i in items if i["source"]==str(Path(newest)/"correction"))
    rest=[i for i in items if i is not new]
    # All attainable offsets, with no duplication or discarded pool entries.
    offsets={0:[]}
    for item in rest:
        for start, group in list(offsets.items()):
            offsets.setdefault(start+item["windows"],group+[item])
    default=sum(i["windows"] for i in items[:items.index(new)])
    for start in [default,*offsets]:
        count=int(hits[start:start+new["windows"]].sum())
        if count:
            prefix=offsets[start]
            order=items if start==default else prefix+[new]+[i for i in rest if i not in prefix]
            return [i["path"] for i in order],count,touched
    raise ValueError("本次采样未覆盖新增纠正，未提交训练。")


def check_file(path, n, payload):
    import torch
    data=torch.load(path,map_location="cpu",weights_only=True)
    need(data["update_count"]==n and data["rank"]==16 and data["scale"]==2.0
         and len(data["adapters"])==129 and data["meta"]["rescue_dirs"]==payload["rescue_dirs"]
         and all(data["meta"][k]==payload[k] for k in ("steps","lr","anchor_weight")), "检查点内容不符")
    for layer in data["adapters"].values():
        a,bb=layer["a"],layer["b"]
        need(a.shape[0]==bb.shape[1]==16 and np.isfinite(a.float().numpy()).all()
             and np.isfinite(bb.float().numpy()).all(), "LoRA 层形状或数值异常")
    need(any(layer["b"].count_nonzero().item() for layer in data["adapters"].values()),"LoRA 未更新")


def probe(client, ep):
    """Probe only stored RGB + state. No returned action ever reaches hardware."""
    with (ep/"rollout.jsonl").open() as f:
        row=json.loads(next(f))
    q=np.asarray(row["state"],np.float32)
    frames=[cv2.cvtColor(cv2.imread(str(ep/row[k])),cv2.COLOR_BGR2RGB) for k in ("front_frame","wrist_frame")]
    chunk,ms,_,_=client.infer(q,*frames,read(ep/"meta.json")["prompt"],use_monitor=False)
    delta=float(np.max(np.abs(chunk[0,:5]-q[:5])))
    need(np.isfinite(chunk).all() and delta<=350, "录像首步预测异常，停止。")
    return dict(source=str(ep),arm_max_ticks=delta,ms=ms)


class Trainer:
    def __init__(self,client,chain):
        self.client=client
        self.chain=chain
        self.count=0
        self.version=len(chain)
        self.client.expected_count=self.version
        self.client.expected_enabled=bool(self.version)

    @property
    def current(self):
        return self.chain[-1]

    def confirm(self):
        h=self.client.health()
        if self.version:
            return verify_active(h,self.version,self.count)
        standby(h)
        need(h["update_count"]==0, "初始计数未清零")
        return h

    def train(self, episodes):
        previous=self.current if self.chain else None
        n=len(self.chain)+1
        if previous:
            need(episodes[:-1]==previous["episodes"] and episodes[-1] not in previous["episodes"],
                 "只允许在已核实的池中新增一条")
        items=pool.build(episodes)
        if previous:
            newest_srcs={str(Path(episodes[-1])/"correction"), str(Path(episodes[-1]))}
            need([i for i in items if i["source"] not in newest_srcs]==previous["items"],
                 "历史训练数据被改动")
        expected=sum(i["windows"] for i in items)
        stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        tag=f"dayB2_1342_{stamp}_v{n:02d}"
        target=ADAPTERS/(tag+".pt")
        steps=NEXT_STEPS if previous else FIRST_STEPS
        dirs,draws,touched=sample_plan(items,n-1,steps,episodes[-1])
        payload=dict(pool.PARAMS,steps=steps, reset_lora=not previous,rescue_dirs=dirs,save_tag=tag)
        h=self.confirm()
        need(not target.exists() and h["update_count"]==n-1, "更新目标或计数冲突")
        path=RECORDS/f"v{n:02d}"
        path.mkdir(parents=True,exist_ok=False)
        write_json(path/"request.json",dict(payload=payload,items=items,episodes=episodes,health=h,newest_draws=draws,
                                           parent=previous and previous["sha256"],pool_version="day_20261215"))
        print("最新纠正预计抽样",draws,"次。")
        print("正在更新",name(n),payload["steps"],"步。请勿重复提交。",flush=True)
        t=monotonic()
        r=post("/adapt",payload)
        write_json(path/"response.json",r)
        need(all(r[k]==payload[k] for k in ("steps","lr","anchor_weight","sup_count","anchor_count"))
             and r["update_count"]==n and r["num_rescue_dirs"]==len(items) and r["num_rescue_samples"]==expected
             and r["cache_hits"]+r["cache_misses"]==touched
             and r["saved_path"]==str(target) and r["adapter_enabled"] and r["adapters_merged"]
             and all(math.isfinite(r[k]) for k in ("train_s","loss_first_5","loss_last_5")), "训练回执不符")
        check_file(target,n,payload)
        self.version=self.client.expected_count=n
        self.client.expected_enabled=True
        self.count=len(items)
        self.confirm()
        probe_result=probe(self.client,Path(episodes[-1]))
        need(self.confirm()["infer_count"]==h["infer_count"]+1,"并发推理，停止")
        v=dict(version=n,model=name(n),parent=previous and previous["sha256"],
               episodes=episodes,items=items,windows=expected,steps=payload["steps"],
               saved_path=str(target),sha256=sha(target),probe=probe_result,ready_s=round(monotonic()-t,2))
        write_json(path/"committed.json",v)
        self.chain.append(v)
        print(f'{name(n)} 已核验，耗时 {v["ready_s"]} 秒。前后五步平均损失 {r["loss_first_5"]} → {r["loss_last_5"]}')
        print("已保存",target)
        return v


@contextmanager
def session(client, chain):
    before=client.health()
    standby(before)
    cfg=dict(reset=True,clear_rescue_dirs=True,enabled=bool(chain),merge_for_inference=True,seed=0)
    if chain:
        last=chain[-1]
        verify(Path(last["saved_path"]),last["sha256"])
        cfg.update(load_path=last["saved_path"])
    trainer=Trainer(client,chain)
    try:
        post("/adapter/mode",cfg)
        trainer.confirm()
        if chain:
            probe(client,Path(last["episodes"][-1]))
            need(trainer.confirm()["infer_count"]==before["infer_count"]+1, "录像检查期间服务被占用")
            print("已恢复并试推理",last["model"],flush=True)
        yield trainer
    finally:
        h=client.health()
        need(not h["adapting"] and h["update_count"] in (trainer.version,trainer.version+1),
             "更新状态不确定，不再切换权重。检查服务与更新目录。")
        restore=dict(enabled=False,reset=True,clear_rescue_dirs=True,merge_for_inference=True,seed=0)
        if before["update_count"]==11 and B2.is_file():
            verify(B2,B2_SHA)
            restore.update(load_path=str(B2))
        post("/adapter/mode",restore)
        after=client.health()
        standby(after)
        need(after["update_count"] in (0,before["update_count"]), "恢复计数异常")
        client.expected_enabled=False
        client.expected_count=after["update_count"]
        print("已恢复待机 Base，局间检查点保留。")


def bootstrap():
    import run
    import support as s
    if status():
        print("已有首版，不重复训练。")
        return
    run.score(RESULT,save=True)
    summary=read(RESULT/"summary.json")
    need(all(str(i) in summary["credited_trials"] for i in range(1,5)), "第一轮（4条）尚未完成")
    keys=sorted(int(k) for k in summary["credited_trials"])
    episodes=[summary["credited_trials"][str(k)] for k in keys]
    need(all(not read(Path(ep)/"meta.json")["adapter_enabled"] for ep in episodes), "初始化只使用冻结 Base 的两轮")
    client=s.PolicyHTTPClient(s.DEFAULT_SERVER_URL)
    try:
        with session(client,[]) as trainer:
            trainer.train(episodes)
    finally:
        client.close()
