"""Offline regression checks on the recorded retries and the pinned training loader."""
import json
from pathlib import Path
import tempfile
import shutil

import numpy as np
import quality
import run
from recover_p08 import REVIEWED, SESSION, RESULT
from replay_alarm import replay
from simulate import collect
from stall import fast_stall, alarm_source


def test_fast():
    rows = [dict(state=[0]*6) for i in range(60)]
    chunks = [dict(phase="pre", step=i, monitor=dict(active=True, ema=.3)) for i in range(0,60,10)]
    mon = dict(active=True, ema=.3)
    assert fast_stall(rows, chunks, [0]*6, mon)["alarm"]
    assert not fast_stall(rows, chunks, [0]*6, dict(mon,ema=.34))["alarm"]
    assert not fast_stall(rows, chunks, [0]*5+[90], mon)["alarm"]
    assert not fast_stall(rows, chunks, [0]*6, dict(mon,active=False))
    closed = [dict(state=[0]*5+[2200]) for _ in rows]
    assert not fast_stall(closed, chunks, closed[-1]["state"], mon)["alarm"]
    moving_grip = [0]*5+[2610]
    assert alarm_source(dict(alarm=False),fast_stall(closed,chunks,moving_grip,mon))=="grip_stall"
    assert not fast_stall(closed,chunks,moving_grip,dict(mon,ema=.34))["alarm"]
    assert not fast_stall(closed,chunks,[46]+moving_grip[1:],mon)["alarm"]
    assert not fast_stall(rows, chunks, [0]*6, dict(mon,ema=.65))["alarm"]
    assert not fast_stall(rows[:-10], chunks[:-1], [0]*6, mon)
    rows[-8]["state"][1] = 40
    assert not fast_stall(rows, chunks, [0]*6, mon)["alarm"]
    print("PASS fast alert, warmup, progress, grip, completion gate, move-and-return")


def test_quality():
    actions = [dict(step=i, safe_act=[0]*5+[v], clutch_target=[0]*5+[w], grip_latched=True,
                    rate_clipped=v!=w, bounds_clipped=False) for i,(v,w) in
               enumerate([(1200,1200),(1550,2010),(1900,2250),(2100,2100)])]
    def flags(seg):
        q=dict(warnings=[],flags=[],gripper_rate_steps=[])
        quality.check_actions(seg,q)
        return q["flags"]
    assert not flags(actions)
    assert flags(actions[:-1])
    assert flags([*actions[:-1],dict(actions[-1],grip_latched=False)])
    assert flags([actions[0],dict(actions[1],bounds_clipped=True),*actions[2:]])
    assert flags([actions[0],dict(actions[1],safe_act=[5]+[0]*4+[1550]),*actions[2:]])
    assert flags([actions[0],dict(actions[1],safe_act=[0]*5+[1549]),*actions[2:]])
    seg=[dict(step=i,safe_act=[10*i]*6,rate_clipped=False) for i in range(20)]
    q=dict(flags=[],warnings=[],repeats=dict(front=[4,5,6]))
    quality.select_segments(seg, q)
    assert q["flags"]
    print("PASS sustained freeze, unsynced, bounds, arm slew and gripper consistency")


def check_samples(ep, src, q):
    short = ep/"correction"
    train = [json.loads(line) for line in (short/"trajectory.jsonl").read_text().splitlines()]
    samples, stats = collect(None,[str(short)],stride=2,min_chunk_len=5)
    assert len(samples)==q["windows"] and stats["kept_human_frames"]==q["kept"]
    assert all(r["phase"]=="human" and r["control_mode"] in ("human","excluded") for r in train)
    repeats = set(q["repeats"]["front"]+q["repeats"]["wrist"])
    covered = set()
    for s in samples:
        start, n = s["key"][1], s["valid_len"]
        batch = train[start:start+n]
        indices = [r["source_step"] for r in batch]
        assert indices == list(range(indices[0],indices[0]+n)) and repeats.isdisjoint(indices)
        assert all(r["control_mode"]=="human" for r in batch)
        assert np.array_equal([src[j]["safe_act"] for j in indices],s["act_arr"][:n])
        assert np.array_equal(src[indices[0]]["state"], s["state"])
        for cam in ("front","wrist"):
            assert Path(s[cam+"_path"]).samefile(ep/src[indices[0]][cam+"_frame"])
        covered.update(indices)
    assert set(q["close_steps"]+q["gripper_rate_steps"]) <= covered
    print("PASS loader",ep.name,len(samples),"windows,",len(covered),"unique source actions")


def test_retries():
    with tempfile.TemporaryDirectory(dir=RESULT.parent) as tmp:
        root=Path(tmp)
        src=RESULT/SESSION
        session=root/SESSION
        session.mkdir()
        for j,p in enumerate(sorted(src.glob("trial_01_P08_r1_21*"))[:3]):
            assert replay(p)["new_step"]==[100,120,120][j]
            ep=session/p.name
            ep.mkdir()
            m=json.loads((p/"meta.json").read_text())
            m.update(episode_dir=str(ep))
            (ep/"meta.json").write_text(json.dumps(m))
            shutil.copyfile(p/"rollout.jsonl",ep/"rollout.jsonl")
            (ep/"frames").symlink_to(p/"frames")
            if not j:
                assert not m["clean_confirmed"] and not run.load_record(ep)["accepted"]
                continue
            name,slot,_,_,_,count=REVIEWED[j-1]
            assert name==ep.name
            rows=[json.loads(line) for line in (ep/"rollout.jsonl").read_text().splitlines()]
            q=quality.inspect(ep,m,rows)
            assert not q["flags"] and q["warnings"] and q["windows"]==count
            review=dict(episode_dir=str(ep), confirmed=True, credited_trial=slot,
                        meta_sha256=quality.sha(ep/"meta.json"),rollout_sha256=quality.sha(ep/"rollout.jsonl"))
            m.update(quality=q,accepted=True,clean_confirmed=True,credited_trial=slot)
            quality.export(ep,m,rows,review)
            check_samples(ep,rows,q)
            if (p/"correction/review.json").exists():
                check_samples(p,rows,q)
        rest=run.score(root,True)
        assert [r["trial"] for r in rest]==[2,3,4,6,7,8,9,10,11,12]
        summary=json.loads((root/"summary.json").read_text())
        assert summary["per_point"]["P08"]==2 and summary["windows"]==122 and summary["archived"]==1
        rp=ep/"correction/review.json"
        review=json.loads(rp.read_text())
        for bad in (1,2):
            rp.write_text(json.dumps(dict(review,credited_trial=bad)))
            try:
                run.score(root)
            except SystemExit:
                continue
            raise AssertionError("invalid slot accepted")
        print("PASS retry review, resume, same-point and duplicate guards")


if __name__=="__main__":
    test_fast()
    test_quality()
    test_retries()
