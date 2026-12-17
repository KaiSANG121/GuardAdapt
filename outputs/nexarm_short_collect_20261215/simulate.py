"""Offline tests on Ubuntu. Stub serial ports, cameras, terminal and server. No live controls."""

import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import serial


def reject(*a, **kw):
    raise AssertionError("hardware or network call not permitted")


serial.Serial = reject
import cv2

cv2.VideoCapture = reject
import numpy as np
import run
import base
import feedback as f
import handoff as h
import support as s
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus


def pkt(q):
    return f.build_frame(255, 96, f.struct.pack("<6h", *map(int, q)))


class Wire:
    def __init__(self, bus, case):
        self.is_open = True
        self.bus = bus
        self.tx = []
        self.case = case
        self.leader = isinstance(bus, h.LeaderBus)
        self.buf = b""
        self.injected = 0

    def close(self):
        self.is_open = False

    def reset_input_buffer(self):
        self.buf = b""

    @property
    def in_waiting(self):
        return len(self.buf)

    def read(self, n):
        r = self.buf[:n]
        self.buf = self.buf[n:]
        return r

    def write(self, frame):
        self.tx.append(frame)
        b = self.bus
        if frame == f.QUERY:
            q = [1902, 2624, 1795, 1468, 2107, 1680] if self.leader else s.DEFAULT_HOME_POSE.copy()
            if self.leader:
                if self.case=="unsynced" and (b.step or 0)<38:
                    q[5]=1600
                if self.case == "bad_leader" and b.phase == "human":
                    q[4] = 544
                elif self.case == "leader_debug":
                    if b.phase == "align" and self.injected == 0:
                        self.injected += 1
                        self.buf = b"[POS] 2058 2691 1685 1438 2082 1713\r\n" + pkt(q)
                        return len(frame)
                    if b.phase == "human" and self.injected == 1:
                        self.injected += 1
                        self.buf = bytes.fromhex(
                            "5b504f535d203230353820323639312031363835203134333820323038322031"
                        )
                        return len(frame)
            elif (
                b.phase == "pre"
                and b.step == 1
                and (self.case == "persistent" or self.case == "once" and not self.injected)
            ) or (b.phase == "stationary" and self.case == "static"):
                q[4] = 544
                self.injected += 1
            elif self.case == "daytime_pool" and b.phase == "human":
                if b.step < 34:
                    q[2] = 1559 + min(max(0, b.step - 12), 16) * 30
                elif b.step == 34:
                    q[2] = 1880
                elif b.step == 35:
                    q[2] = 1700
                else:
                    q[2] = 1559
                if b.step == 28: q[5] = 1600
                elif b.step == 29: q[5] = 1850
                elif b.step == 30: q[5] = 2100
                elif b.step in (31, 32, 33): q[5] = 2250
                elif b.step == 34: q[5] = 1950
                elif b.step == 35: q[5] = 1650
                elif b.step >= 36: q[5] = 1361
            if self.leader and b.phase=="human":
                if self.case=="daytime_pool":
                    q[2]+=min(max(0,b.step-12),16)*30
                    if b.step==28: q[5]=1600
                    elif b.step==29: q[5]=1850
                    elif b.step==30: q[5]=2100
                    elif b.step>=31: q[5]=2250
                elif self.case=="daytime_stalled_pre":
                    q[2]=1559+min(b.step,20)*25
                    if b.step>=30: q[5]=2200
                origin = 62 if self.case=="fast" else 0 if self.case=="first" else 12
                if self.case in ("again","choose_second","immediate") and b.step>= (37 if self.case=="immediate" else 49):
                    origin = 37 if self.case=="immediate" else 49
                if self.case in ("long","fixed_limit"):
                    q[0]+=abs((b.step-origin)%40-20)*6
                else:
                    q[0]+=max(0,b.step-origin)*5
            self.buf = pkt(q)
        return len(frame)


class Cam:
    is_connected = False

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    index=0
    def read_latest(self):
        self.index+=1
        return np.full((480,640,3),self.index%250,dtype=np.uint8)



import ast
import hashlib
import pathlib
import zipfile
from typing import Any
import quality


def metadata_loader():
    src=(base.ROOT/"real_robot/serve_nexarm_pi05.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest()=="de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72"
    node=next(x for x in ast.walk(ast.parse(src)) if getattr(x,"name","")=="_collect_rescue_metadata")
    env=dict(np=np,Any=Any,pathlib=pathlib,json=json,HORIZON=20)
    exec(ast.get_source_segment(src,node),env)
    return env[node.name]


collect=metadata_loader()



class TestHTTP:
    def __init__(self,*a):
        self.calls = 0
        self.phase_calls = 0
        self.phases = 0

    def health(self):
        return dict(base.BASE_EXPECTED, update_count=11, infer_count=self.calls)

    def close(self):
        pass

    def monitor_reset(self, metric, alpha):
        self.phase_calls=0
        self.phases+=1
        return dict(metric=metric, alpha=alpha, threshold=6)

    def monitor_end_episode(self):
        pass


def test(case):
    wires={}
    start = 62 if case=="fast" else 0 if case=="first" else 12
    original=h.hardware

    class Client(TestHTTP):
        def infer(self,q,a,b,prompt,use_monitor):
            if case=="network_error":
                raise RuntimeError("simulated inference failure")
            assert use_monitor and q[4]!=544
            self.calls+=1
            self.phase_calls+=1
            alarm=case not in ("early","first","no_alarm","fast") and self.phase_calls==1
            mon=dict(active=True, metric="max_stall", threshold=6, alarm=alarm, score=10.0 if alarm else 0.0,progress=.5,ema=.3)
            return np.tile(q,(20,1)),10.,11.,mon

        def health(self):
            data=super().health()
            if case=="stale" and self.calls:data["adapter_enabled"]=True
            return data

    def hardware(out):
        robot, leader = original(out)
        robot.cameras=dict(front=Cam(),wrist=Cam())
        return robot, leader

    def connect(bus):
        w=Wire(bus,case)
        wires[w.leader]=w
        bus._serial=w

    tty_state = {"starts": 0, "decisions": 0}
    class TTY:
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def flush(self): pass
        def wait_key(self,keys,*a):
            if keys=="nx":
                tty_state["starts"]+=1
                return "x" if case=="cancel_start" else "n"
            if keys=="yn" and case=="choose_second":
                tty_state["decisions"]+=1
                return "n" if tty_state["decisions"]==1 else "y"
            if keys=="ndx":
                tty_state["starts"]+=1
                if case=="all" and tty_state["starts"]<=12:return "n"
                if case=="skip" and tty_state["starts"]==2:return "d"
                if case=="retry" and tty_state["starts"]==2:return "n"
                return "x"
            return {"bx":"x" if case=="no_home" else "b",
                    "yn":"n" if case=="reject" or (case=="retry" and tty_state["starts"]==1) else "y",
                    "sfa":"a" if case=="abort" else "f" if case=="postfail" else "s"}[keys]
        def poll_key(self):
            bus=wires[False].bus
            if bus.phase=="pre" and bus.step==start:
                if case=="auto":return "q"
                if case in ("no_alarm","ignore"):return None
                return "h"
            if bus.phase=="align":return "q" if case=="cancel" else "g"
            if bus.phase=="human":
                if case=="empty" and bus.step==12:return "r"
                if case=="unsynced" and bus.step==37:return "r"
                if case=="fixed_limit":return "t" if bus.step in (28,400,900) else None
                if case in ("again","choose_second") and bus.step==74:return "r"
                if case=="immediate" and bus.step==62:return "r"
                target={"too_short":16, "five":17, "unsynced":42,"long":322}.get(case,start+25)
                if bus.step==target:return "q" if case=="stop_human" else "r"
            if bus.phase=="post":
                if case=="immediate":return {37:"h",74:"q"}.get(bus.step)
                if case in ("again","choose_second"):return {49:"h",86:"q"}.get(bus.step)
                if bus.step==bus_stop:return "q"
            return None
    bus_stop={"five":29,"too_short":28,"unsynced":54,"long":334}.get(case,start+37)
    def check_start(session,row,q,im):
        session.observed=dict(ok=True)
        return True

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(h,"hardware",hardware),
        patch.object(NexArmMotorsBus,"connect",connect),
        patch.object(s,"CbreakTerminal",TTY),
        patch.object(s,"PolicyHTTPClient",Client),
        patch.object(base.Session,"check_start",check_start),
        patch("time.sleep",lambda *a: None),
        patch("signal.signal",lambda *a:None),
        patch.object(h,"POLICY_LIMIT",80 if case=="fast" else 40),
        patch.object(h,"HUMAN_LIMIT",20 if case=="timeout" else h.HUMAN_LIMIT),
    ):
        root=Path(tmp)
        out=root/"session_1"
        out.mkdir()
        try:
            run.live(out, run.plan(), 11)
        except RuntimeError as exc:
            assert case=="network_error" and "simulated" in str(exc)
            assert wires[False].bus.tripped and not any(b[4]==97 for b in wires[False].tx)
        except SystemExit as exc:
            assert case in ("persistent","bad_leader","static","stale"), (case,exc)
            assert "反馈异常" in str(exc) or (case=="stale" and "Base" in str(exc))
            assert wires[False].bus.tripped and not list(out.glob("*/meta.json"))
            assert not any(b[4]==68 and b[5]==0 for b in wires[False].tx)
            assert not any(json.loads(l)["phase"]=="home_begin" for l in (out/"feedback.jsonl").read_text().splitlines())
        else:
            assert case not in ("persistent","bad_leader","static","stale","network_error")
            rest=run.score(root,True)
            sm=json.loads((root/"summary.json").read_text())
            count=12 if case=="all" else int(case in ("ok","skip","fast","leader_debug","retry","five","postfail","no_home",
                "early","first","empty","unsynced","again","choose_second","immediate","stop_human","timeout","fixed_limit","long"))
            assert sm["accepted"]==count==12-len(rest), (case,sm["accepted"],count)
            assert len(sm["post_fail_dirs"])==int(case=="postfail")
            paths=sorted(out.glob("trial_*/meta.json"))
            assert len(paths)==(12 if case=="all" else 0 if case=="cancel_start" else 2 if case=="retry" else 1)
            if case=="retry":assert sm["archived"]==1 and rest[0]["point"]=="P03"
            if case=="skip":assert rest[0]["point"]=="P03"
            if case=="ok":
                new=root/"session_2"
                new.mkdir()
                run.live(new,rest,11)
                assert run.score(root,True)[0]["point"]=="P05"
            for mp in paths:
                m=json.loads(mp.read_text())
                assert not m["learning"] and not m["adapter_enabled"] and not m["added_to_rescue_pool"]
                rows=[json.loads(l) for l in (mp.parent/"rollout.jsonl").read_text().splitlines()]
                assert m["steps_executed"]==len(rows) and m["frames_saved"]==m["frames_expected"]
                assert all(r["step"]==i and r["state"][4]!=544 for i,r in enumerate(rows))
                assert len(list((mp.parent/"frames").glob("*.jpg")))==2*m["frames_expected"]
                if case in ("no_alarm","ignore","auto","cancel"):assert not m["human_steps"]
                if case in ("early","first"):assert m["request_source"]=="operator" and m["pre_alarm_step"] is None
                events=[json.loads(l)["event"] for l in (mp.parent/"events.jsonl").read_text().splitlines()]
                if case=="unsynced":assert "return_wait_sync" in events and m["return_s"] is not None
                if case=="timeout":assert m["end_reason"]=="human_timeout"
                if case=="fixed_limit":
                    assert "extend" not in events and m["end_reason"]=="human_timeout"
                    assert h.HUMAN_LIMIT*h.DT==45 and m["human_steps"]==900
                if case=="stop_human":assert m["end_reason"]=="human_end"
                if m["accepted"]:
                    n={"five":5,"timeout":20,"unsynced":30,"long":310,"fixed_limit":900}.get(case,25)
                    lo = 49 if case=="choose_second" else start
                    assert m["human_steps"]==n and m["human_first"]==lo
                    phases=["pre"]*start+["human"]*n
                    if case in ("again","immediate","choose_second"):
                        assert len(m["interventions"])==2 and m["total_human_steps"]==50
                        assert m["intervention"]==(2 if case=="choose_second" else 1)
                        assert m["interventions"][1]["request_source"]=="repeat"
                        phases+=["post"]*(0 if case=="immediate" else 12)+["human"]*25
                    if case not in ("stop_human","timeout","fixed_limit"):
                        phases+=["post"]*12
                        assert rows[-12]["chunk_step"]==0
                    else:
                        assert not m["post_policy_steps"] and m["return_s"] is None
                    assert [r["phase"] for r in rows]==phases
                    assert m["post_policy_steps"]==phases.count("post")
                    assert quality.valid_controls(m,rows)
                    mixed=rows.copy()
                    mixed[lo]=dict(rows[lo],control_mode="policy")
                    assert not quality.valid_controls(m,mixed)
                    if case in ("early","again"):
                        assert not quality.valid_controls(dict(m,request_source="invalid"),rows)
                    if case=="fast":
                        assert m["pre_alarm_source"]=="fast_stall" and m["pre_alarm_step"]==60
                        assert m["server_first_alarm"] is None and m["monitor_alarms"]==0
                        assert not rows[60]["monitor"]["alarm"]
                    elif case not in ("early","first"):
                        assert m["pre_alarm_step"]==0
                        assert m["pre_alarm_source"]=="max_stall"
                    d=Path(m["correction_dir"])
                    human=[json.loads(l) for l in (d/"trajectory.jsonl").read_text().splitlines()]
                    assert len(human)==n and all(r["control_mode"]=="human" and r["source_step"]==i+lo for i,r in enumerate(human))
                    items,stats=collect(None,[str(d)],stride=2,min_chunk_len=5)
                    assert stats["raw_human_frames"]==n and len(items)==m["quality"]["windows"]>0
                    for x in items:
                        j=x["key"][1]
                        assert Path(x["front_path"]).is_file() and Path(x["wrist_path"]).is_file()
                        assert np.allclose(x["act_arr"][:x["valid_len"]],[r["safe_act"] for r in human[j:j+x["valid_len"]]])
                else:
                    assert not (mp.parent/"correction").exists()
        assert not any(w.is_open for w in wires.values())
        if case=="cancel_start":assert not wires
        if wires:assert all(b[4]==96 or (b[4]==98 and b[5]==0) for b in wires[True].tx)
        if case=="leader_debug":assert wires[True].injected==2

def replay():
    root = base.ROOT / "outputs"
    files = sorted((root / "ood_base_only_20261214").glob("*/*/trajectory.jsonl"))
    assert len(files) == 10
    caught = []
    for path in files:
        states = [json.loads(l)["state"] for l in path.read_text().splitlines()]
        with tempfile.TemporaryDirectory() as tmp:
            bus = f.FeedbackBus(
                type("Cfg", (), dict(port="/dev/null", baudrate=1000000)), tmp, s.SAFE_MIN, s.SAFE_MAX
            )
            frames = iter([pkt(states[0])] + [pkt(q) for q in states])
            bus._serial = w = Wire(bus, "daytime_pool")

            def write(packet):
                assert packet == f.QUERY
                w.buf = next(frames)
                return len(packet)

            w.write = write
            while True:
                # Stop exactly at the last recorded measurement.
                if bus.query_id == len(states) + 1:
                    break
                assert bus.read_positions()[4] != 544
            if bus.recoveries:
                caught.append(json.loads((path.parent / "meta.json").read_text())["point"])
            bus.disconnect()
    assert caught == ["P04", "P09"]


def test_torque_settle():
    with tempfile.TemporaryDirectory() as tmp:
        bus = f.FeedbackBus(
            type("Cfg", (), dict(port="/dev/null", baudrate=1000000)), tmp, s.SAFE_MIN, s.SAFE_MAX
        )
        bus._serial = Wire(bus, "ok")
        sleeps = []
        with patch("time.sleep", lambda t: sleeps.append(t)):
            bus.set_torque(True)
            assert sleeps == [0.02, 0.15], sleeps
            sleeps.clear()
            bus.set_torque(False)
            assert sleeps == [0.02], sleeps
        bus.disconnect()
    print("PASS torque_settle")



def archived():
    parent = base.ROOT/"outputs/online_D_u01_plus_20261214/session_20261214_173336_544931"
    for p in ["P03","P08"]:
        ep=parent/("trial_"+p)
        m=json.loads((ep/"meta.json").read_text())
        rows=[json.loads(l) for l in (ep/"trajectory.jsonl").read_text().splitlines()]
        # Only exercise the image and action checks here. Old episodes did not require alarms.
        n_exp=sum(1 for i,r in enumerate(rows) if r["phase"] in ("pre","human") or i==0 or rows[i-1]["phase"]=="human")
        m.update(pre_alarm_step=0,frames_saved=n_exp,frames_expected=n_exp)
        q=quality.inspect(ep,m,rows)
        assert 0 < q["windows"]<=m["quality"]["windows"],q
        assert len(q["close_steps"])==(2 if p=="P03" else 1),q
        if m["adapter_enabled"]:
            assert "权重异常" in q["flags"]
        assert any("重抓" in msg for msg in q["warnings"])==(p=="P03"),q
        if p=="P03":
            assert q["close_steps"][0] in q["excluded_steps"] and q["close_steps"][1] not in q["excluded_steps"]
        print("PASS historical regrasp check",p,q["close_steps"],q["flags"])
        if p=="P08":
            i=q["kept_first"]
            rows[i]["front_frame"]=rows[i-1]["front_frame"]
            assert any("重复帧" in flag for flag in quality.inspect(ep,m,rows)["flags"])
            print("PASS repeated boundary frame")

def test_post_episode_settle_j6():
    """Post-episode gripper opening >600 ticks after timeout/end must track smoothly without tripping home_begin."""
    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "ep"
        ep_dir.mkdir()
        bus = f.FeedbackBus(type("C", (), dict(port="/dev/null", baudrate=1000000)), ep_dir, s.SAFE_MIN, s.SAFE_MAX)
        bus.last = [2189, 1424, 2056, 1474, 2043, 1976]
        seq = iter([
            [2190, 1425, 2056, 1474, 2043, 1650],
            [2192, 1428, 2057, 1476, 2042, 1380],
            [2194, 1430, 2057, 1478, 2043, 1211],
            [2194, 1430, 2057, 1478, 2043, 1211],
        ])
        class FakeSer:
            is_open = True
            buf = b""
            def close(self): self.is_open = False
            def reset_input_buffer(self): self.buf = b""
            @property
            def in_waiting(self): return len(self.buf)
            def read(self, n): r, self.buf = self.buf[:n], self.buf[n:]; return r
            def write(self, fr):
                if fr == f.QUERY:
                    self.buf = pkt(next(seq, [2194, 1430, 2057, 1478, 2043, 1211]))
                return len(fr)
        bus._serial = FakeSer()
        robot = type("R", (), dict(bus=bus))()
        ep = type("E", (), dict(robot=robot, stop={"flag": False}, rows=[{}]))()
        with patch("time.sleep", lambda *a: None):
            h.Episode.settle_feedback(ep)
            bus.phase = "home_begin"
            q = bus.read_positions(confirm=True)
        assert not bus.tripped and bus.recoveries == 0 and q[-1] == 1211
        bus.disconnect()
    print("PASS post-episode J6 settle prevents false home_begin trip")


def test_b2pool_daytime_only():
    """Verify b2pool builds both hum_* and pre_* slices solely from today episodes with zero 20261214 refs."""
    import b2pool as pool
    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp) / "results"
        sess_dir = res_dir / "session_sim"
        with patch.object(pool, "RESULT", res_dir), patch.object(pool, "WORK", res_dir / "day_b2"), patch.object(base, "RESULT", res_dir):
            wires = {}
            orig_hw = h.hardware
            class FakeClient(TestHTTP):
                def infer(self, q, a, bb, prompt, use_monitor):
                    self.calls += 1; self.phase_calls += 1
                    return np.tile(q, (20, 1)), 10., 11., dict(active=True, metric="max_stall", threshold=6, alarm=False, score=0., progress=.5, ema=.3)
            tty_s = [0]
            class TTY:
                def __enter__(self): return self
                def __exit__(self, *a): pass
                def flush(self): pass
                def wait_key(self, keys, *a):
                    if keys in ("nx", "ndx"):
                        tty_s[0] += 1
                        return "n" if tty_s[0] == 1 else "x"
                    return {"bx": "b", "yn": "y", "sfa": "s"}[keys]
                def poll_key(self):
                    bus = wires[False].bus
                    if bus.phase == "pre" and bus.step == 12: return "h"
                    if bus.phase == "align": return "g"
                    if bus.phase == "human" and bus.step == 37: return "r"
                    if bus.phase == "post" and bus.step == 49: return "q"
                    return None
            def mk_hw(out):
                r, l = orig_hw(out); r.cameras = dict(front=Cam(), wrist=Cam()); return r, l
            def mk_conn(bus):
                w = Wire(bus, "daytime_pool"); wires[w.leader] = w; bus._serial = w
            sess_dir.mkdir(parents=True)
            with (
                patch.object(h, "hardware", mk_hw),
                patch.object(NexArmMotorsBus, "connect", mk_conn),
                patch.object(s, "CbreakTerminal", TTY),
                patch.object(s, "PolicyHTTPClient", FakeClient),
                patch.object(base.Session, "check_start", lambda sess, row, q, im: setattr(sess, "observed", dict(ok=True)) or True),
                patch("time.sleep", lambda *a: None),
                patch("signal.signal", lambda *a: None),
                patch.object(h, "POLICY_LIMIT", 40),
            ):
                run.live(sess_dir, run.plan(), 11)
            ep_dir = next(sess_dir.glob("trial_*/"))
            with patch.object(run, "RESULT", res_dir):
                items = pool.build([str(ep_dir)])
            roles = [it["role"] for it in items]
            assert roles == ["correction", "approach"], roles
            assert "prehum_" in Path(items[1]["path"]).name, items[1]
            assert items[0]["source"] != items[1]["source"]
            assert all("20261214" not in it["path"] and "diag_balanced" not in it["source"] for it in items)
            assert sum(it["windows"] for it in items) >= 12
            roll = pool.lines(ep_dir / "rollout.jsonl")
            for idx, r in enumerate(roll):
                if r["phase"] == "pre":
                    r["state"][2] = 1559.0 + min(idx, 12) * 38.0
            (ep_dir / "rollout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roll))
            it_pre = pool.approach_from_episode(ep_dir)
            assert it_pre is not None and Path(it_pre["path"]).name.startswith("pre_"), it_pre
    print("PASS b2pool daytime-only hum+pre build with zero old data")


if __name__=="__main__":
    with patch("http.client.HTTPConnection", reject), patch("subprocess.run",reject):
        for case in ("ok","cancel_start","fast","five","too_short","empty","early","first","no_alarm","ignore","auto","cancel","stop_human","unsynced",
                     "choose_second","immediate","fixed_limit","long",
                     "timeout","again","reject","postfail","retry","no_home","skip","abort","leader_debug","once",
                     "persistent","bad_leader","static","network_error","stale","all"):
            with contextlib.redirect_stdout(io.StringIO()):
                test(case)
            print("PASS",case)
        test_torque_settle()
        archived()
        replay()
        print("PASS 6000 historical states with P04/P09 anomalies")
        test_post_episode_settle_j6()
        test_b2pool_daytime_only()
