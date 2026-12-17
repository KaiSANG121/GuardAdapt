"""Credit one operator-confirmed P08 episode, then perform one authorized B2 update.

Default is a rehearsal on temporary copies. Never opens cameras or robot ports.
"""
import argparse
import datetime
import fcntl
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import b2pool as pool
import interepisode as online
import quality
import run
from base import ROOT, RESULT, need, verify
from b2pool import read, lines

EP = RESULT/"session_20261214_215327_935800/trial_09_P08_r3_215455"
META = "7567541b71af382756b87379c4ebca228a7f1015cdc8b5e022da6c41e2e84f8a"
ROLLOUT = "9b9a2f24a0f24c47d094b64f97dffa2fab5fd3f8c782b4140464e5acfa61f731"
V1 = "70cc9930cb93dc3ef265a341f21643aebcd5f57b382468a7848279d5f5298683"


def check_slice(ep):
    m,rows = pool.source(ep)
    need(m["quality"]["windows"]==len(pool.sample_info(ep/"correction"))==62
         and all(r["control_mode"]=="excluded" for r in rows[:76])
         and pool.closure(rows)==122, "开屉段掩码异常")
    item=pool.human(ep)
    need(item["covers_close"], "B2 未覆盖本次开屉")
    data=lines(Path(item["path"])/"trajectory.jsonl")
    need([r["source_step"] for r in data]==list(range(302,424))
         and all(r["control_mode"]=="human" for r in data), "B2 窗口越界")
    print("PASS P08 原始步骤 302–423，B2",item["windows"],"个窗口，已覆盖实际闭爪。")
    return item


def recover(apply):
    chain=online.history()
    need(chain and chain[0]["sha256"]==V1, "起始版本不匹配")
    free=run.score(RESULT)
    verify(EP/"meta.json", META)
    verify(EP/"rollout.jsonl", ROLLOUT)
    verify(EP/"events.jsonl", "2b898afdcb933be91fc85ee5ed2c52ffc2f8d87edf83d9c3d78686566cb91676")
    m=read(EP/"meta.json")
    rows=lines(EP/"rollout.jsonl")
    q=quality.inspect(EP,m,rows,adapter_sha=V1)
    need(m["home_reached"] and m["outcome"]=="success" and m["trial"]==9 and m["point"]=="P08"
         and m["clean_confirmed"] is None and not m["accepted"] and m["human_first"]==200
         and m["human_last"]==423 and m["quality"]["close_steps"]==[200,323]
         and not q["flags"] and q["inherited_closed"] and q["close_steps"]==[323]
         and q["attempt_first"]==276 and q["excluded_steps"]==list(range(200,276))
         and q["windows"]==62, "复核结果与操作者确认的片段不符")
    current=run.load_record(EP)
    if current["accepted"]:
        need(current["credited_trial"]==9 and current["quality"]==q, "复核结果不一致")
    else:
        need(any(r["trial"]==9 for r in free) and not (EP/"correction").exists(), "第九项已有记录")
    if str(EP) in chain[-1]["episodes"]:
        need(current["accepted"] and chain[1]["episodes"][-1]==str(EP),"已训练记录不符")
        print("该条已加入 ShortB2_02，不重复训练。")
        if apply:
            run.score(RESULT,True)
        return
    need(len(chain)==1 and len(chain[0]["episodes"])==8, "版本已变，请核对")
    review=dict(episode_dir=str(EP),meta_sha256=META,rollout_sha256=ROLLOUT,
                confirmed=True,credited_trial=9,original_flags=m["quality"]["flags"],
                reason="操作者确认采纳有效开屉段并做一次局间微调。接管时已有闭爪，从重新张开后保留。",
                reviewed_at=datetime.datetime.now().astimezone().isoformat())
    m.update(accepted=True,clean_confirmed=True,credited_trial=9,quality=q)
    with tempfile.TemporaryDirectory(dir=RESULT.parent) as folder:
        root=Path(folder)
        copy=root/EP.parent.name/EP.name
        copy.mkdir(parents=True)
        shutil.copyfile(EP/"rollout.jsonl",copy/"rollout.jsonl")
        (copy/"frames").symlink_to(EP/"frames")
        run.write_json(copy/"meta.json",dict(read(EP/"meta.json"),episode_dir=str(copy)))
        tmp_review=dict(review,episode_dir=str(copy),meta_sha256=quality.sha(copy/"meta.json"))
        quality.export(copy,dict(m,episode_dir=str(copy)),rows,tmp_review)
        with patch.object(pool,"RESULT",root),patch.object(pool,"WORK",root/"preview"):
            item=check_slice(copy)
            previous=chain[-1]["items"]
            items=previous[:8]+[item]+previous[8:]
            _,draws,_=online.sample_plan(items,1,online.NEXT_STEPS,str(copy))
            print("预计新增样本抽取",draws,"次，B2 共",sum(r["windows"] for r in items),"个窗口。")
    if not apply:
        return
    import support as s
    client=s.PolicyHTTPClient(s.DEFAULT_SERVER_URL)
    try:
        online.standby(client.health())
        if not current["accepted"]:
            quality.export(EP,m,rows,review)
        run.score(RESULT,True)
        check_slice(EP)
        with online.session(client,chain) as trainer:
            v=trainer.train(trainer.current["episodes"]+[str(EP)])
            need(v["version"]==2 and v["steps"]==10,"更新结果异常")
    finally:
        client.close()
    run.score(RESULT,True)
    online.status()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply",action="store_true")
    args=ap.parse_args()
    with (ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recover(args.apply)
