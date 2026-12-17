"""Inspect individual corrections. Keep policy actions out of the exported dataset."""
import hashlib
import json
import os

import cv2
import numpy as np

from base import need, write_json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_actions(seg, q):
    """Only a brief, verifiable gripper slew limit may be accepted after review."""
    clips = q["gripper_rate_steps"]
    if not seg[-1]["grip_latched"]:
        q["flags"].append("夹爪未同步")
    run = 0
    for i, r in enumerate(seg):
        sent, wanted = r["safe_act"], r["clutch_target"]
        if r["bounds_clipped"]:
            q["flags"].append("人控段越界限幅")
            return
        if not r["rate_clipped"]:
            if sent != wanted:
                q["flags"].append("人控指令与目标不一致")
                return
            run = 0
            continue
        if not i or not r["grip_latched"] or sent[:5] != wanted[:5]:
            q["flags"].append("接管起始、未同步或臂关节限速")
            return
        # Reconstruct exactly what Episode.send issued, never substitute raw leader actions.
        prev = seg[i-1]["safe_act"][5]
        delta = wanted[5] - prev
        run += 1
        if (abs(delta) <= 350 or sent[5] != prev + np.clip(delta, -350, 350)
                or run > 4 or i == len(seg)-1):
            q["flags"].append("夹爪限速持续过久、未追上或记录不符")
            return
        clips.append(r["step"])
    if clips:
        q["warnings"].append(f"仅夹爪短时限速 {len(clips)} 步，保留实际下发指令")


def trimmed(seg):
    """Half-open range matching the server's stationary trim. Ignore motionless fragments."""
    skip = 0
    while skip < len(seg) and seg[skip]["rate_clipped"]:
        skip += 1
    if len(seg)-skip < 2:
        return None
    acts = np.asarray([r["safe_act"] for r in seg[skip:]], np.float32)
    moving = np.flatnonzero(np.max(np.abs(np.diff(acts, axis=0)), axis=1) >= 4)
    if not moving.size:
        return None
    return skip+max(0, int(moving[0])-2), min(len(seg), skip+int(moving[-1])+6)


def select_segments(seg, q):
    # The pinned loader splits on non-human rows before trim. Never stitch across a
    # missing observation, interpolate actions, or include still-only fragments.
    lo = seg[0]["step"]
    whole = trimmed(seg)
    if whole is None:
        q["flags"].append("未检测到有效移动")
        return
    start, stop = whole
    stale = sorted({x-lo for xs in q["repeats"].values() for x in xs if start <= x-lo < stop})
    if any(c-a == 2 for a,c in zip(stale, stale[2:])):
        q["flags"].append("训练保留段连续多步无新图像")
        return
    if stale:
        q["warnings"].append(f"训练段中 {len(stale)} 步图像重复，分段排除，不跨缺口取样")
    begin = 0
    for end in stale + [len(seg)]:
        span = trimmed(seg[begin:end])
        if span and span[1]-span[0] >= 5:
            a, b = (lo+begin+j for j in span)
            q["segments"].append(dict(first=lo+begin, last=lo+end-1, kept_first=a, kept_last=b-1))
            q["kept"] += b-a
            q["windows"] += len(range(a, b-4, 2))
        begin = end+1
    if not q["segments"]:
        q["flags"].append("排除重复帧并裁切后没有连续 5 步有效动作")
        return
    q.update(kept_first=q["segments"][0]["kept_first"], kept_last=q["segments"][-1]["kept_last"])
    included = {i for s in q["segments"] for i in range(s["first"], s["last"]+1)}
    q["excluded_steps"] = [r["step"] for r in seg if r["step"] not in included]


def final_grasp(seg, q):
    """Count new closures only. A closed hand at takeover belongs to the previous controller."""
    closed = seg[0]["state"][5] > 1900 or (
        not seg[0]["grip_latched"] and seg[0]["safe_act"][5] > 1900)
    inherited = closed
    opened = None
    start = 0
    for i, r in enumerate(seg):
        g = r["safe_act"][5]
        if closed and g < 1600:
            closed, opened = False, i
        elif not closed and r["grip_latched"] and g > 1900:
            closed = True
            q["close_steps"].append(r["step"])
            if opened is not None:
                start = opened
    if inherited:
        q["inherited_closed"] = True
        q["warnings"].append("接管时已闭爪，不计作一次人工抓取")
    if len(q["close_steps"]) > 1:
        q["warnings"].append("检测到重抓，只评最后一次尝试")
    if start:
        # Keep from the first verified open frame of this attempt, not from
        # the previous grip or its release slew. Leave original records intact.
        last_close = q["close_steps"][-1] - seg[0]["step"]
        start = next((i for i in range(start, last_close) if seg[i]["grip_latched"]
                      and not seg[i]["rate_clipped"] and seg[i]["state"][5] < 1600
                      and seg[i]["safe_act"][5] < 1600), None)
        if start is None:
            q["flags"].append("重开夹爪未核实，无法分离有效抓取")
            return 0
        q["attempt_first"] = seg[start]["step"]
        q["warnings"].append(f"已排除前 {start} 步，从第 {q['attempt_first']} 步重新张爪起评估")
    return start


def valid_controls(m, rows):
    """Check every boundary. Keep the original one-intervention format readable."""
    if len(rows)!=m["steps_executed"]:
        return False
    parts = m.get("interventions")
    if parts is None:
        if m["pre_alarm_step"] is None or not 0 < m["human_first"] or m["return_s"] is None or not m["post_policy_steps"]:
            return False
        parts = [m]
    elif (not parts or not any(all(m.get(k)==v for k,v in p.items()) for p in parts)
          or sum(p["human_steps"] for p in parts)!=m["total_human_steps"]):
        return False
    alarm = m["pre_alarm_step"]
    if alarm is not None and alarm > parts[0]["human_first"]:
        return False
    cursor = 0
    expected = []
    for i,p in enumerate(parts,1):
        lo, hi = p["human_first"], p["human_last"]+1
        if not cursor <= lo < hi <= len(rows) or hi-lo!=p["human_steps"]:
            return False
        post = hi if hi < len(rows) and rows[hi]["phase"]=="post" else None
        if p["post_first"]!=post:
            return False
        if p["return_s"] is None and (hi!=len(rows) or m["end_reason"] not in ("human_end","human_timeout")):
            return False
        if "interventions" in m:
            source = "repeat" if i>1 else "operator" if alarm is None else "after_alarm"
            if (p["request_source"]!=source or p["intervention"]!=i or p["request_s"] is None
                    or p["engaged_s"] is None or p["request_s"]>p["engaged_s"]
                    or any(r.get("intervention")!=i for r in rows[lo:hi])):
                return False
        expected.extend(["pre" if i==1 else "post"]*(lo-cursor))
        expected.extend(["human"]*(hi-lo))
        cursor = hi
    expected.extend(["post"]*(len(rows)-cursor))
    frames = sum(phase in ("pre", "human") or i==0 or expected[i-1]=="human" for i,phase in enumerate(expected))
    return (m["frames_expected"]==frames and m["post_policy_steps"]==expected.count("post")
            and all(r["step"]==i and r["phase"]==expected[i]
                    and r["control_mode"]==("human" if expected[i]=="human" else "policy")
                    for i,r in enumerate(rows)))


def inspect(ep, m, rows, *, adapter_sha=None):
    flags = []
    q = dict(flags=flags, warnings=[], kept=0, windows=0, close_steps=[], repeats={},
             gripper_rate_steps=[], segments=[], excluded_steps=[])
    if m["feedback_recoveries"] or m["frames_dropped"] or m["frame_writer_error"] or m["frames_saved"] != m["frames_expected"]:
        flags.append("回读或图像记录异常")
    online = bool(adapter_sha and m.get("adapter_sha256")==adapter_sha and m.get("online")
                  and m.get("adapters_merged") and m.get("weight_mode")=="merged")
    if not m["weight_verified"] or m["adapter_enabled"] != online or bool(adapter_sha)!=online:
        flags.append("权重异常")
    if m["end_reason"] not in ("end", "timeout", "human_end", "human_timeout", "cancel"):
        flags.append(m["end_reason"])
    lo = m["human_first"]
    if lo is None or m["human_last"] is None:
        flags.append("无人控动作")
        return q
    hi = m["human_last"]+1
    if not valid_controls(m, rows):
        flags.append("接管记录或控制段不符")
        return q
    if m["return_s"] is None:
        q["warnings"].append("人控期间结束，未交还。只在有效纠正已完成时采纳")
    seg = rows[lo:hi]
    acts = np.asarray([r["safe_act"] for r in seg], np.float32)
    if (acts.shape != (len(seg), 6) or not np.isfinite(acts).all()
            or not np.isfinite([r["clutch_target"] for r in seg]).all()
            or not np.isfinite([r["state"] for r in seg]).all()):
        flags.append("非有限值或动作维度异常")
        return q
    check_actions(seg, q)
    start = final_grasp(seg, q)
    for k in ("front","wrist"):
        prev = None
        duplicates = []
        for j,r in enumerate(seg):
            if r.get(k+"_frame") != f"frames/{k}_{lo+j:05d}.jpg":
                flags.append(k + " 重复帧路径或编号异常")
                return q
            file = ep / r[k+"_frame"]
            image = cv2.imread(str(file))
            if image is None or image.shape != (480,640,3):
                flags.append("图像损坏")
                return q
            digest = sha(file)
            if digest == prev:
                duplicates.append(lo+j)
            prev = digest
        q["repeats"][k] = duplicates
    select_segments(seg[start:], q)
    q["excluded_steps"][:0] = [r["step"] for r in seg[:start]]
    return q


def export(ep, m, rows, review=None):
    """Link, without re-encoding, just the human segment. Commit the folder atomically."""
    need(m["accepted"] and m["clean_confirmed"] and not m["quality"]["flags"], "无效短纠正")
    stage = ep / ".correction_staging"
    dst = ep / "correction"
    stage.mkdir()
    (stage / "frames").mkdir()
    seg = rows[m["human_first"]:m["human_last"]+1]
    need(len(seg)==m["human_steps"], "人控段不符")
    excluded = set(m["quality"]["excluded_steps"])
    with (stage / "trajectory.jsonl").open("x") as output:
        for i,raw in enumerate(seg):
            need(raw["phase"]=="human" and raw["control_mode"]=="human", "混入策略动作")
            row = dict(raw, source_step=raw["step"], step=i, source_t_rel_s=raw["t_rel_s"],
                       t_rel_s=round(raw["t_rel_s"]-seg[0]["t_rel_s"],4))
            if row["source_step"] in excluded:
                row.update(control_mode="excluded", source_control_mode="human")
            if row["source_step"] < m["quality"].get("attempt_first", 0):
                need(row["control_mode"]=="excluded", "先前抓取未屏蔽")
                row["excluded_attempt"] = True
            for k in ("front","wrist"):
                frame = f"frames/{k}_{i:05d}.jpg"
                os.link(ep/raw[k+"_frame"], stage/frame)
                row[k+"_frame"] = frame
            print(json.dumps(row, allow_nan=False), file=output)
    digest = sha(stage/"trajectory.jsonl")
    write_json(stage/"meta.json", dict(
        mode="LIVE", source_episode=str(ep), episode_dir=str(dst), prompt=m["prompt"], point=m["point"],
        trial=m["trial"], rep=m["rep"], reference_sha256=m["reference_sha256"], model=m["model"],
        stage="human_correction", whole_task_outcome=m["outcome"], clean_confirmed=True, fps=m["fps"],
        steps_executed=len(seg), human_steps=len(seg), frames_saved=len(seg), frames_dropped=0,
        source_first=m["human_first"], source_last=m["human_last"], trajectory_sha256=digest,
        kept=m["quality"]["kept"], windows=m["quality"]["windows"],
        quality=m["quality"], credited_trial=m.get("credited_trial", m["trial"]),
        include_policy_tail=False))
    if review is not None:
        write_json(stage/"review.json", dict(review, quality=m["quality"], correction_sha256=digest))
    stage.rename(dst)
    return str(dst), digest
