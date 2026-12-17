"""One-time, idempotent review of the two operator-confirmed P08 retries. No hardware I/O."""
import argparse
import fcntl
import json
import datetime

import quality
import run
from base import RESULT, ROOT, need, verify

SESSION = "session_20261214_210244_432080"
# original name, credited slot, raw metadata and rollout hashes, reviewed warning, window count
REVIEWED = (
    ("trial_01_P08_r1_210455", 1,
     "ade7413e9768bdc389c76f6c4c1cb02edef0231a20ff306c0584ddc8a84fafdf",
     "df31ed1e1609fd3f1686302fe9ff4500c8b642245eb08a40831a0e677e482c85",
     "front 训练保留段出现相邻重复帧", 60),
    ("trial_01_P08_r1_210639", 5,
     "33f9657a4b3665a1b6a0f4e838523dcd03087b2cf18ce75333b29b94ae7b71f9",
     "21e923307fe4a9b911e0a1e558ad7746a19dd705830cd6e99d22b78ffb1a3c65",
     "人控段未同步或发生限幅", 62),
)


def recover(apply):
    free = {r["trial"]: r["point"] for r in run.score(RESULT)}
    pending = []
    for name, slot, meta_hash, rollout_hash, flag, count in REVIEWED:
        ep = RESULT / SESSION / name
        verify(ep/"meta.json", meta_hash)
        verify(ep/"rollout.jsonl", rollout_hash)
        original = json.loads((ep/"meta.json").read_text())
        need(original["quality"]["flags"] == [flag] and original["outcome"] == "success"
             and original["point"] == "P08" and original["clean_confirmed"] is None
             and original["weight_mode"] == "base_only" and not original["learning"], "原始局信息不符")
        rows = [json.loads(line) for line in (ep/"rollout.jsonl").read_text().splitlines()]
        q = quality.inspect(ep, original, rows)
        need(not q["flags"] and q["windows"] == count and q["repeats"] == original["quality"]["repeats"]
             and q["close_steps"] == original["quality"]["close_steps"]
             and q["gripper_rate_steps"] == ([] if slot == 1 else [439,440,441]), "复核检查不一致")
        print(name, "原始第 1 轮，计入 P08 配额", slot, q["warnings"], count, "个窗口")
        current = run.load_record(ep)
        if current["accepted"]:
            need(current["credited_trial"] == slot and current["quality"] == q, "复核结果不一致")
            continue
        need(free.get(slot) == "P08" and not (ep/"correction").exists(), "计划项已占用或存在未完成的导出")
        review = dict(episode_dir=str(ep), meta_sha256=meta_hash, rollout_sha256=rollout_hash,
                      confirmed=True, credited_trial=slot, original_flags=[flag],
                      reason="操作者确认后两次接管有效，已核对双视角、控制段和下发动作。",
                      reviewed_at=datetime.datetime.now().astimezone().isoformat())
        updated = dict(original, accepted=True, clean_confirmed=True, quality=q, credited_trial=slot)
        pending.append((ep, updated, rows, review))
    if apply:
        for args in pending:
            quality.export(*args)
        run.score(RESULT, save=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with (ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recover(args.apply)
