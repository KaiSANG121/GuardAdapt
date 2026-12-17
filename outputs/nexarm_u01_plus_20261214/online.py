"""Session ledger and supervised inter-episode updates. No robot or camera control."""
from pathlib import Path
import hashlib
import http.client
import json
import math
import time
import zipfile

import base as b
from base import need, write_json, verify

POINTS = ("P03", "P08", "P01")
GOAL = 3
ADAPTERS = b.ROOT / "checkpoints/nexarm_arm_c_adapters"
CFG = dict(steps=4, sup_count=8, anchor_count=4, anchor_weight=2.0, micro=4, lr=5e-5,
           stride=2, min_chunk_len=5, trim_start_steps=0, trim_still=True, include_policy_tail=False,
           reset_lora=False, accumulate=False, seed=0)
RESET = dict(enabled=False, reset=True, seed=0, clear_rescue_dirs=True, merge_for_inference=True)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan():
    original = {r["point"]: r for r in b.plan()}
    return [dict(original[p], stage="online_D_u01_plus", block="open_only", model="assigned_at_start", condition="assigned_at_start", trial=i, base_trial=original[p]["trial"])
            for i, p in enumerate(POINTS, 1)]


def write_once(api, body):
    # A timeout is ambiguous. Never re-send an update/reset.
    need(api in ("/adapt", "/adapter/mode"), "接口不符")
    conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=120)
    try:
        conn.request("POST", api, json.dumps(body).encode(), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        result = json.loads(resp.read())
        if resp.status != 200 or result.get("status") != "ok":
            raise RuntimeError(f"{api} HTTP {resp.status} {result}")
        return result
    finally:
        conn.close()


def check_health(h, count, pool):
    enabled = count > 0
    expected = dict(b.BASE_EXPECTED, update_count=count, rescue_dirs_count=pool,
                    adapter_enabled=enabled, adapters_merged=enabled, merge_for_inference=True,
                    weight_mode="merged" if enabled else "base_only", velanc_pool_size=100)
    bad = [k for k,v in expected.items() if h.get(k) != v]
    need(not bad, f"策略、回放池或监控状态不符 {bad}，停止。")
    return h


def activate(client, updates):
    # When resuming, discard old cache, load exactly the last verified checkpoint and
    # explicitly supply the complete session-only pool on the next /adapt.
    h = client.health()
    need(b.base(h), "启动时需要 Base 推理模式。")
    cfg = dict(RESET)
    if updates:
        last = updates[-1]
        verify(Path(last["saved_path"]), last["sha256"])
        cfg.update(load_path=last["saved_path"], enabled=True)
    write_once("/adapter/mode", cfg)
    client.expected_count = len(updates)
    client.pool_size = 0
    return client.confirm()


def disable(client):
    h = client.health()
    need(not h["adapting"], "服务仍在更新，暂不切换。请保留日志。")
    write_once("/adapter/mode", {"enabled":False,"merge_for_inference":True})
    h = client.health()
    need(b.base(h), "未能确认服务返回 Base。")
    print("已核验服务恢复 Base 推理，已保存的检查点保留。")
    return h



PRIOR = b.ROOT / "outputs/online_D_1342_20261214"
P03 = PRIOR / "session_20261214_171033_450958/trial_P03"
SEED_FILE = ADAPTERS / "ood1342_D_session_20261214_171033_450958_trial_P03_u01.pt"
SEED_SHA = "97a5cd1c3a6a6841895dea18e6bc19f63ea5adc37ea8bd77c66182d8de8aefab"


def seed():
    """Verify the existing update, never re-run it or silently fall back to Base."""
    for line in (b.HERE/"u01.sha256").read_text().splitlines():
        digest,rel=line.split("  ",1)
        verify(b.ROOT/rel,digest)
    verify(SEED_FILE,SEED_SHA)
    old=read(PRIOR/"summary.json")
    need(old["updates"]==1 and old["trials"]==5 and not old["pending"] and not old["remaining"],
         "首轮状态不符，不能补测。")
    initial=old["checkpoints"][0]
    need(initial["sha256"]==SEED_SHA and initial["saved_path"]==str(SEED_FILE)
         and initial["rescue_dirs"]==[str(P03)] and initial["episode_dir"]==str(P03)
         and initial["update_count"]==1 and initial["windows"]==70
         and initial==read(P03/"meta.json")["update"], "首轮 U01 记录不符。")
    return initial


def history(folder, report=False):
    rows, updates, blocked = [], [seed()], []
    ordered = plan()
    for ep in sorted(folder.glob("session_*/trial_*"), key=lambda d:(d.parent.name,POINTS.index(d.name[6:]))):
        meta = ep/"meta.json"
        if not meta.exists():
            print("未完成判分，保留现场日志，不加入训练", ep)
            continue
        m = read(meta)
        need(len(rows) < len(ordered) and m["point"] == ordered[len(rows)]["point"]
             and m["trial"] == len(rows)+1 and m["episode_dir"] == str(ep)
             and m["update_count"] == len(updates), "历史排程或更新链不符，停止。")
        u = m.get("update")
        if u:
            need(m["added_to_rescue_pool"] and u["update_count"] == len(updates)+1
                 and u["rescue_dirs"] == [x["episode_dir"] for x in updates]+[str(ep)]
                 and u["episode_dir"] == str(ep), "纠正池顺序不符")
            verify(ep/"trajectory.jsonl",u["trajectory_sha256"])
            verify(Path(u["saved_path"]),u["sha256"])
            updates.append(u)
        elif m.get("decision") == "pending":
            blocked.append(str(ep))
        if (ep/"pending.json").exists():
            blocked.append(str(ep))
        rows.append(m)
    todo = ordered[len(rows):] if len(updates)<GOAL else []
    print(f"补测已判分 {len(rows)}/{len(ordered)} 局，新增更新 {len(updates)-1}/2 次，累计 U{len(updates):02d}。")
    for m in rows:
        print(m["point"],m["model"],m["outcome"],m["end_reason"],m["decision"],
              f'人控 {m["human_seconds"]:.2f} 秒')
    if updates:
        print("最新检查点", updates[-1]["saved_path"])
    if report and folder.exists():
        write_json(folder/"summary.json", dict(points=list(POINTS),goal=GOAL,trials=len(rows),seed_updates=1,added_updates=len(updates)-1,
            updates=len(updates),pending=blocked,remaining=[r["point"] for r in todo],
            checkpoints=updates,autonomous_successes=sum(m["autonomous_success"] for m in rows)))
        if rows:
            fields = "trial point model update_count outcome end_reason autonomous_success opening_only human_first human_last human_steps human_seconds request_s engaged_s return_s post_policy_steps first_alarm feedback_recoveries frames_dropped decision episode_dir".split()
            b.write_csv(folder/"trials.csv",[{k:m[k] for k in fields} for m in rows])
    need(not blocked, "有未确认更新，禁止重发或续跑。请保留现场输出和 pending.json。")
    if not todo:
        print("补测到此结束。请核对结果后再做冻结评估。")
    else:
        print("剩余点位", " → ".join(r["point"] for r in todo), "，达到更新目标即停。")
    return todo, updates


def inspect_human(ep, m, rows):
    """Only consider a single successful opening; never label policy actions as human."""
    if not (m["home_requested"] and m["weight_verified"] and m["single_success"]
            and m["end_reason"]=="end" and m["outcome"]=="success" and m["opening_only"]
            and m["post_policy_steps"] and m["return_s"] is not None):
        return "skip_outcome", {}
    if (m["frames_dropped"] or m["frame_writer_error"] or m["feedback_recoveries"]
        or m["frames_saved"]!=len(rows) or len(rows)!=m["steps_executed"]):
        return "skip_recording", {}
    import numpy as np
    import cv2
    lo, hi = m["human_first"], m["post_first"]
    if not (0<lo<hi<len(rows) and hi-lo==m["human_steps"] and hi-lo>=20):
        return "skip_segment", {}
    seg = rows[lo:hi]
    if not all(r["step"]==i and r["phase"]==("pre" if i<lo else "human" if i<hi else "post")
               and r["control_mode"]==("human" if lo<=i<hi else "policy") for i,r in enumerate(rows)):
        return "skip_partition", {}
    if any(r["rate_clipped"] or r["bounds_clipped"] or r["clutch_target"]!=r["safe_act"] for r in seg):
        return "skip_clipped", {}
    acts = np.array([r["safe_act"] for r in seg],dtype=np.float32)
    states = np.array([r["state"] for r in seg],dtype=np.float32)
    if not (np.isfinite(acts).all() and np.isfinite(states).all() and seg[-1]["grip_latched"]):
        return "skip_labels", {}
    moving = np.where(np.max(np.abs(np.diff(acts,axis=0)),axis=1)>=4)[0]
    if not moving.size:
        return "skip_static", {}
    start = max(0,int(moving[0])-2)
    end = min(len(seg),int(moving[-1])+6)
    audit = dict(kept=end-start,windows=len(range(0,end-start-CFG["min_chunk_len"]+1,CFG["stride"])))
    for k in ["front","wrist"]:
        last = None
        n = kept_repeats = 0
        for j,r in enumerate(seg):
            p = ep/r[k+"_frame"]
            im = cv2.imread(str(p))
            if im is None or im.shape != (480,640,3):
                return "skip_bad_image", audit
            digest = sha(p)
            if last==digest:
                n += 1
                # Include the boundary case where the later image starts the kept segment.
                if start<=j<end:
                    kept_repeats += 1
            last = digest
        audit[k+"_duplicates"] = n
        audit[k+"_kept_duplicates"] = kept_repeats
    audit["kept_first"]=lo+start
    audit["kept_last"]=lo+end-1
    if audit["kept"]<20 or audit["windows"]<CFG["sup_count"]:
        return "skip_short",audit
    if audit["front_kept_duplicates"] or audit["wrist_kept_duplicates"]:
        return "review_repeats",audit
    return "eligible",audit


def probe(client, ep):
    """Inference on a saved start observation only. Never dispatch these actions."""
    import cv2
    import numpy as np
    import support
    with (ep/"trajectory.jsonl").open() as f:
        row = json.loads(next(f))
    q = np.asarray(row["state"],np.float32)
    frames = [cv2.cvtColor(cv2.imread(str(ep / row[k+"_frame"])),cv2.COLOR_BGR2RGB)
              for k in ("front","wrist")]
    chunk,ms,_,_ = client.infer(q,*frames,support.DEFAULT_PROMPT,use_monitor=False)
    d = float(np.abs(chunk[0,:5]-q[:5]).max())
    need(np.isfinite(chunk).all() and d<=350, "录像首帧试推理异常，停止。")
    return dict(infer_ms=ms,arm_max_ticks=d)


def train(client, ep, m, updates):
    client.confirm()
    n = len(updates)+1
    need(n==client.expected_count+1 and n<=GOAL and m["decision"]=="eligible",
         "更新次数或样本不符")
    dirs = [v["episode_dir"] for v in updates]+[str(ep)]
    need(n in (2,3) and updates[0]==seed() and dirs[0]==str(P03)
         and len(set(dirs))==n and all(Path(d).parents[1]==ep.parents[1] for d in dirs[1:]),
         "只允许首轮 P03 和本次补测的新有效纠正。")
    tag = f"ood1342_Dplus_{ep.parent.name}_{ep.name}_u{n:02d}"
    target = ADAPTERS/(tag+".pt")
    marker = ep/"pending.json"
    need(not target.exists() and not marker.exists(), "目标或请求已存在，停止以免重复更新。")
    payload = dict(CFG, rescue_dirs=dirs,save_tag=tag)
    write_json(marker, payload)
    m["decision"]="pending"
    write_json(ep/"meta.json",m)
    t = time.monotonic()
    res = write_once("/adapt",payload)
    wall = time.monotonic()-t
    write_json(ep/"response.json",res)
    need(all(res.get(k)==CFG[k] for k in ["steps","sup_count","anchor_count","anchor_weight","lr"])
         and res["num_rescue_dirs"]==n and res["update_count"]==n and res["adapters_merged"]
         and res["adapter_enabled"] and res["weight_mode"]=="merged" and res["saved_path"]==str(target)
         and all(math.isfinite(res[k]) for k in ("loss_first_5","loss_last_5","train_s")),
         "更新返回字段不符")
    need(res["num_rescue_samples"]==sum(read(Path(d)/"meta.json")["quality"]["windows"] for d in dirs),
         "训练窗口数不符")
    need(zipfile.is_zipfile(target),"检查点未完整写入")
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None,"检查点 CRC 异常")
    client.expected_count = client.pool_size = n
    client.confirm()
    result = probe(client,ep)
    ready = time.monotonic()-t
    after = client.confirm()
    update = dict(episode_dir=str(ep),trajectory_sha256=sha(ep/"trajectory.jsonl"),rescue_dirs=dirs,
        update_count=n,saved_path=str(target),sha256=sha(target),windows=res["num_rescue_samples"],
        wall_s=round(wall,3),ready_s=round(ready,3),probe=result,request=payload,after=after)
    m.update(update=update,decision=f"U{n:02d}",added_to_rescue_pool=True)
    write_json(ep/"meta.json",m)
    marker.rename(ep/"request.json")
    updates.append(update)
    print(f"已完成 U{n:02d}，4 步更新 {wall:.2f} 秒，含检查及录像试推理 {ready:.2f} 秒。")
    print("已保存",target)
