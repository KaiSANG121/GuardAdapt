"""Daytime-only B2 pre+human dataset builder. Zero reuse of 2026-12-14 data."""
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

WORK = RESULT / "day_b2"
SERVER_SHA = "de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72"
LOADER = dict(stride=2, min_chunk_len=5, trim_still=True, trim_start_steps=0, include_policy_tail=False)
PARAMS = dict(LOADER, sup_count=8, anchor_count=4, micro=4, anchor_weight=1.5, lr=1e-4,
              accumulate=False, seed=0)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@lru_cache
def loader():
    path = ROOT / "real_robot/serve_nexarm_pi05.py"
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
    return next((i for i, r in enumerate(rows)
                 if not r.get("excluded_attempt") and r.get("control_mode") == "human"
                 and r["safe_act"][5] > 1700), None)


def usable(rows):
    close = closure(rows)
    if close is None:
        return False
    count = 0
    for r in rows[max(0, close - 20):]:
        count = count + 1 if r["control_mode"] == "human" and not (not count and r["rate_clipped"]) else 0
        if count >= 5:
            return True
    return False


def source(ep):
    """Validate against the scored correction and never promote an excluded or autonomous row."""
    import run
    m = run.load_record(ep)
    d = ep / "correction"
    need(ep.parents[1] == RESULT and m["episode_dir"] == str(ep) and m["correction_dir"] == str(d)
         and m["accepted"] and m["clean_confirmed"] and m["weight_verified"] and m["home_reached"]
         and m["outcome"] in ("success", "fail") and not m["quality"]["flags"]
         and m["reference_sha256"] == b.REF_SHA and not m["feedback_recoveries"], "短纠正来源不符")
    verify(d / "trajectory.jsonl", m["correction_sha256"])
    rows = lines(d / "trajectory.jsonl")
    raw = lines(ep / "rollout.jsonl")
    blocked = set(m["quality"]["excluded_steps"])
    need(len(rows) == m["human_steps"] and m["human_last"] + 1 - m["human_first"] == len(rows), "人控长度有误")
    for i, r in enumerate(rows):
        j = m["human_first"] + i
        need(r["source_step"] == j and r["step"] == i and raw[j]["control_mode"] == "human"
             and raw[j]["phase"] == r["phase"] == "human" and r["state"] == raw[j]["state"]
             and bool(r.get("excluded_attempt")) == (j < m["quality"].get("attempt_first", 0))
             and (not r.get("excluded_attempt") or j in blocked)
             and r["safe_act"] == raw[j]["safe_act"] and r["control_mode"] == ("excluded" if j in blocked else "human"),
             "短纠正与原始接管不一致")
        for cam in ("front_frame", "wrist_frame"):
            need((d / r[cam]).samefile(ep / raw[j][cam]), "短纠正图像来源不符")
    return m, rows


def materialize(label, ep, rows, keep, role, prompt, close=None, source_tag=None):
    data = []
    prev = {}
    for i, r in enumerate(rows):
        if i not in keep:
            continue
        mode = r["control_mode"]
        if role == "approach":
            hashes = {k: hashlib.sha256((ep / r[k]).read_bytes()).digest() for k in ("front_frame", "wrist_frame")}
            mode = "excluded" if any(prev.get(k) == v for k, v in hashes.items()) else "human"
            prev = hashes
        data.append(dict(r, source_control_mode=r["control_mode"], supervision=role, control_mode=mode))
    need(data and all(right["step"] == left["step"] + 1 for left, right in zip(data, data[1:])), "数据切片断裂")
    encoded = "".join(json.dumps(r, allow_nan=False) + "\n" for r in data).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    root = WORK / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    dst = root / (label + "_" + digest[:12])
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "slice"
            stage.mkdir()
            (stage / "frames").symlink_to((ep / "frames").resolve(), target_is_directory=True)
            (stage / "trajectory.jsonl").write_bytes(encoded)
            write_json(stage / "meta.json", dict(prompt=prompt, source_dir=str(ep), supervision=role,
                                                 closure=close, trajectory_sha256=digest))
            stage.rename(dst)
    verify(dst / "trajectory.jsonl", digest)
    need((dst / "frames").samefile(ep / "frames") and read(dst / "meta.json")["source_dir"] == str(ep),
         "切片来源改变")
    samples = sample_info(dst)
    need(samples, f"没有 B2 合法窗口 {label}")
    covered = set()
    hashes = hashlib.sha256()
    for s in samples:
        j = s["key"][1]
        batch = data[j - data[0]["step"]:j - data[0]["step"] + s["valid_len"]]
        need(len(batch) == s["valid_len"] and all(r["control_mode"] == "human" for r in batch)
             and np.array_equal(s["act_arr"][:len(batch)], [r["safe_act"] for r in batch])
             and np.isfinite(s["state"]).all() and np.isfinite(s["act_arr"]).all(), "窗口包含无效动作")
        covered.update(r["step"] for r in batch)
        for cam in ("front_path", "wrist_path"):
            buf = Path(s[cam]).read_bytes()
            im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
            need(im is not None and im.shape == (480, 640, 3), "训练画面异常")
            hashes.update(hashlib.sha256(buf).digest())
    return dict(path=str(dst), source=source_tag or str(ep),
                role=role, sha256=digest, images_sha256=hashes.hexdigest(),
                windows=len(samples), close_step=close, covers_close=close in covered if close is not None else None)


def human(ep):
    m, rows = source(ep)
    need(usable(rows), "该纠正不含适合 B2 的闭合后窗口")
    close = closure(rows)
    return materialize("hum_" + ep.parent.name + "_" + ep.name, ep / "correction", rows,
                       range(max(0, close - 20), len(rows)), "correction", m["prompt"], close,
                       source_tag=str(ep / "correction"))


def _longest_contiguous(indices):
    best, cur = [], []
    for i in indices:
        if cur and i != cur[-1] + 1:
            if len(cur) > len(best):
                best = cur
            cur = [i]
        else:
            cur.append(i)
    if len(cur) > len(best):
        best = cur
    return best


def approach_from_episode(ep):
    """Extract a genuinely moving Home->handle approach (>=250 J3 ticks) from Base pre, else open human approach."""
    m = read(ep / "meta.json")
    if not m.get("weight_verified") or not ep.is_relative_to(RESULT):
        return None
    if not m.get("adapter_enabled"):
        rows = lines(ep / "rollout.jsonl")
        pre = [r for r in rows if r.get("phase") == "pre"]
        arr = next((i for i, r in enumerate(pre) if r["state"][2] >= 1950), None)
        if arr is not None:
            keep_range = range(0 if arr <= 75 else max(0, arr - 55), min(len(pre), max(10, arr - 5)))
            valid = [
                i for i in keep_range
                if pre[i].get("control_mode") == "policy"
                and pre[i].get("front_frame") and pre[i].get("wrist_frame")
                and (ep / pre[i]["front_frame"]).is_file() and (ep / pre[i]["wrist_frame"]).is_file()
                and not pre[i].get("bounds_clipped") and not pre[i].get("rate_clipped")
                and pre[i]["step"] == i
            ]
            span = _longest_contiguous(valid)
            if len(span) >= 5 and pre[span[-1]]["state"][2] - pre[span[0]]["state"][2] >= 250:
                return materialize(
                    "pre_" + ep.parent.name + "_" + ep.name,
                    ep, pre, set(span), "approach", m["prompt"], source_tag=str(ep),
                )

    corr_dir = ep / "correction"
    if not (corr_dir / "trajectory.jsonl").is_file():
        return None
    corr_rows = lines(corr_dir / "trajectory.jsonl")
    cl = closure(corr_rows)
    if cl is None:
        return None
    arr_h = next((i for i, r in enumerate(corr_rows[:cl]) if r["state"][2] >= 1950), None)
    if arr_h is None:
        return None
    keep_range = range(0, min(cl, max(10, arr_h + 1)))
    valid = [
        i for i in keep_range
        if corr_rows[i].get("control_mode") == "human"
        and corr_rows[i]["safe_act"][5] < 1700
        and corr_rows[i].get("front_frame") and corr_rows[i].get("wrist_frame")
        and (corr_dir / corr_rows[i]["front_frame"]).is_file() and (corr_dir / corr_rows[i]["wrist_frame"]).is_file()
        and not corr_rows[i].get("bounds_clipped")
        and corr_rows[i]["step"] == i
    ]
    span = _longest_contiguous(valid)
    if len(span) < 5 or corr_rows[span[-1]]["state"][2] - corr_rows[span[0]]["state"][2] < 250:
        return None
    return materialize(
        "prehum_" + ep.parent.name + "_" + ep.name,
        corr_dir, corr_rows, set(span), "approach", m["prompt"], source_tag=str(ep),
    )


def build(episodes):
    need(episodes and len(set(episodes)) == len(episodes), "回放池为空或重复")
    hum_items = [human(Path(p)) for p in episodes]
    pre_items = [it for p in episodes if (it := approach_from_episode(Path(p))) is not None]
    need(pre_items, "当前示范中未找到可用日间 pre 接近段（请确认保存了 Base pre 帧）")
    items = hum_items + pre_items
    for item in items:
        label = Path(item["source"]).parent.name if item["role"] == "correction" else Path(item["path"]).name
        note = "闭合帧已屏蔽，仅使用其余有效窗口" if item["covers_close"] is False else ""
        print(label, item["windows"], "窗口", note)
    print(f"B2 候选窗口（零旧数据）总计 {sum(i['windows'] for i in items)}：人工 {sum(i['windows'] for i in hum_items)}，日间 Base pre {sum(i['windows'] for i in pre_items)}")
    return items
