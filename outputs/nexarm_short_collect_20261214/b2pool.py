"""Reproduce Gemini's B2 pre+human selection without rewriting any recorded episode."""
import ast
import hashlib
import json
import pathlib
import tempfile
from pathlib import Path
from typing import Any
from functools import lru_cache

import cv2
import numpy as np
import base as b
from base import ROOT, RESULT, need, verify, write_json

WORK = RESULT / "short_b2"
REFERENCE = ROOT / "outputs/diag_balanced_ablation_20261214"
SCRIPT_SHA = "97214bad3d3a9525f28223c424cb3a1213fd7035b959267573673fb6685e0ff9"
SERVER_SHA = "de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72"
PRE = ("hf_P03", "hf_P08", "d1_P03", "d1_P08", "d2_P03", "d2_P08")
LOADER = dict(stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False)
PARAMS = dict(LOADER, sup_count=8, anchor_count=4, micro=4, anchor_weight=1.5, lr=1e-4,
              accumulate=False, seed=0)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@lru_cache
def loader():
    # Evaluate only the verified server's pure metadata reader, without loading the model.
    path = ROOT/"real_robot/serve_nexarm_pi05.py"
    verify(path, SERVER_SHA)
    src = path.read_text()
    node = next(n for n in ast.walk(ast.parse(src)) if getattr(n, "name", "") == "_collect_rescue_metadata")
    ns = dict(np=np, Any=Any, json=json, pathlib=pathlib, HORIZON=20)
    exec(ast.get_source_segment(src, node), ns)
    return ns[node.name]


def sample_info(path):
    samples, _ = loader()(None, [str(path)], **LOADER)
    return samples


def closure(rows):
    # Count from the original timestamps even when an excluded row contains closure.
    return next((i for i,r in enumerate(rows) if not r.get("excluded_attempt")
                 and r["safe_act"][5] > 1700), None)


def usable(rows):
    close = closure(rows)
    if close is None:
        return False
    count = 0
    for r in rows[max(0,close-20):]:
        count = count + 1 if r["control_mode"] == "human" and not (not count and r["rate_clipped"]) else 0
        if count >= 5:
            return True
    return False


def source(ep):
    """Validate against the scored correction and never promote an excluded or autonomous row."""
    import run
    m = run.load_record(ep)
    d = ep/"correction"
    need(ep.parents[1] == RESULT and m["episode_dir"] == str(ep) and m["correction_dir"] == str(d)
         and m["accepted"] and m["clean_confirmed"] and m["weight_verified"] and m["home_reached"]
         and m["outcome"] in ("success","fail") and not m["quality"]["flags"]
         and m["reference_sha256"] == b.REF_SHA and not m["feedback_recoveries"], "短纠正来源不符")
    verify(d/"trajectory.jsonl",m["correction_sha256"])
    rows = lines(d/"trajectory.jsonl")
    raw = lines(ep/"rollout.jsonl")
    blocked = set(m["quality"]["excluded_steps"])
    need(len(rows)==m["human_steps"] and m["human_last"]+1-m["human_first"]==len(rows), "人控长度有误")
    for i,r in enumerate(rows):
        j = m["human_first"] + i
        need(r["source_step"]==j and r["step"]==i and raw[j]["control_mode"]=="human"
             and raw[j]["phase"]==r["phase"]=="human" and r["state"]==raw[j]["state"]
             and bool(r.get("excluded_attempt"))==(j < m["quality"].get("attempt_first",0))
             and (not r.get("excluded_attempt") or j in blocked)
             and r["safe_act"]==raw[j]["safe_act"] and r["control_mode"]==("excluded" if j in blocked else "human"),
             "短纠正与原始接管不一致")
        for cam in ("front_frame","wrist_frame"):
            need((d/r[cam]).samefile(ep/raw[j][cam]), "短纠正图像来源不符")
    return m, rows


def materialize(label, ep, rows, keep, role, prompt, close=None):
    # The server uses control_mode as a supervision mask. Preserve the true role separately.
    data = []
    prev = {}
    for i,r in enumerate(rows):
        if i not in keep:
            continue
        mode = r["control_mode"]
        if role == "approach":
            # B2's policy replay is supervision, not another manual intervention.
            hashes = {k: hashlib.sha256((ep/r[k]).read_bytes()).digest() for k in ("front_frame","wrist_frame")}
            mode = "excluded" if any(prev.get(k)==v for k,v in hashes.items()) else "human"
            prev = hashes
        data.append(dict(r, source_control_mode=r["control_mode"], supervision=role, control_mode=mode))
    need(data and all(right["step"]==left["step"]+1 for left,right in zip(data,data[1:])), "数据切片断裂")
    encoded = "".join(json.dumps(r,allow_nan=False)+"\n" for r in data).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    root = WORK/"datasets"
    root.mkdir(parents=True,exist_ok=True)
    dst = root/(label+"_"+digest[:12])
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)/"slice"
            stage.mkdir()
            (stage/"frames").symlink_to((ep/"frames").resolve(), target_is_directory=True)
            (stage/"trajectory.jsonl").write_bytes(encoded)
            write_json(stage/"meta.json",dict(prompt=prompt,source_dir=str(ep),supervision=role,
                                             closure=close,trajectory_sha256=digest))
            stage.rename(dst)
    verify(dst/"trajectory.jsonl",digest)
    need((dst/"frames").samefile(ep/"frames") and read(dst/"meta.json")["source_dir"]==str(ep),
         "切片来源改变")
    samples=sample_info(dst)
    need(samples, f"没有 B2 合法窗口 {label}")
    covered=set()
    hashes=hashlib.sha256()
    for s in samples:
        j=s["key"][1]
        batch=data[j-data[0]["step"]:j-data[0]["step"]+s["valid_len"]]
        need(len(batch)==s["valid_len"] and all(r["control_mode"]=="human" for r in batch)
             and np.array_equal(s["act_arr"][:len(batch)],[r["safe_act"] for r in batch])
             and np.isfinite(s["state"]).all() and np.isfinite(s["act_arr"]).all(), "窗口包含无效动作")
        covered.update(r["step"] for r in batch)
        for cam in ("front_path","wrist_path"):
            buf=Path(s[cam]).read_bytes()
            im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
            need(im is not None and im.shape==(480,640,3), "训练画面异常")
            hashes.update(hashlib.sha256(buf).digest())
    return dict(path=str(dst), source=str(ep), role=role, sha256=digest, images_sha256=hashes.hexdigest(),
                windows=len(samples), close_step=close, covers_close=close in covered if close is not None else None)


def human(ep):
    m,rows=source(ep)
    need(usable(rows), "该纠正不含适合 B2 的闭合后窗口")
    close=closure(rows)
    return materialize("hum_"+ep.parent.name+"_"+ep.name,ep/"correction",rows,
                       range(max(0,close-20),len(rows)),"correction",m["prompt"],close)


def approach(name):
    d=REFERENCE/"datasets/pre"/name
    m=read(d/"meta.json")
    ep=Path(m["episode_dir"])
    need(ep.is_relative_to(ROOT/"outputs") and m["weight_verified"] and m["outcome"]=="success"
         and m["point"]==name.split("_")[1] and (d/"frames").samefile(ep/"frames"), "接近段来源异常")
    rows=lines(ep/"trajectory.jsonl")
    pre=[r for r in rows if r["phase"]=="pre"]
    arr=next((i for i,r in enumerate(pre) if r["state"][2]>=2000),len(pre))
    keep=range(0 if arr<=75 else max(0,arr-55),max(10,arr-5))
    ref=[r for r in lines(d/"trajectory.jsonl") if r["control_mode"]=="human"]
    need([r["step"] for r in ref]==list(keep) and all(pre[i]["step"]==i and pre[i]["control_mode"]=="policy"
         and not pre[i]["bounds_clipped"] and not pre[i]["rate_clipped"]
         and pre[i]["safe_act"]==r["safe_act"] for i,r in zip(keep,ref)), "与 Gemini 接近段不一致")
    return materialize("pre_"+name,ep,pre,keep,"approach",m["prompt"])


def build(episodes):
    verify(REFERENCE/"run_balanced_ablation.py",SCRIPT_SHA)
    need(episodes and len(set(episodes))==len(episodes), "回放池为空或重复")
    items=[human(Path(p)) for p in episodes]+[approach(n) for n in PRE]
    for item in items:
        print(Path(item["source"]).parent.name if item["role"]=="correction" else Path(item["path"]).name,
              item["windows"],"窗口", "闭合帧已屏蔽，仅使用其余有效窗口" if item["covers_close"] is False else "")
    print("B2 候选窗口",sum(i["windows"] for i in items),"其中人工",sum(i["windows"] for i in items if i["role"]=="correction"))
    return items
