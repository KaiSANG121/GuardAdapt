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
                if self.case=="unsynced":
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
            if self.leader and b.phase=="human":
                q[0]+=max(0,b.step-12)*5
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
import online as o


def metadata_loader():
    src=(base.ROOT/"real_robot/serve_nexarm_pi05.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest()=="de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72"
    node=next(x for x in ast.walk(ast.parse(src)) if getattr(x,"name","")=="_collect_rescue_metadata")
    env=dict(np=np,Any=Any,pathlib=pathlib,json=json,HORIZON=20)
    exec(ast.get_source_segment(src,node),env)
    return env[node.name]


collect=metadata_loader()


class Client:
    def __init__(self,case):
        self.case=case
        self.enabled=False
        self.count=1
        self.pool=0
        self.calls=0
        self.adapts=0

    def health(self):
        return dict(base.BASE_EXPECTED, update_count=self.count, infer_count=self.calls,
                    rescue_dirs_count=self.pool, velanc_pool_size=100, merge_for_inference=True,
                    weight_mode="merged" if self.enabled else "base_only",
                    adapter_enabled=self.enabled,adapters_merged=self.enabled)

    def confirm(self):
        return o.check_health(self.health(),self.expected_count,self.pool_size)

    def write(self,api,cfg):
        if api=="/adapter/mode":
            if cfg.get("reset"):
                assert cfg["seed"]==0 and cfg["clear_rescue_dirs"]
                self.count=self.pool=0
            if cfg.get("load_path"):
                if cfg["load_path"]==str(o.SEED_FILE):
                    assert o.sha(o.SEED_FILE)==o.SEED_SHA
                    self.count=1
                else:
                    with zipfile.ZipFile(cfg["load_path"]) as z:
                        self.count=int(z.read("count"))
            self.enabled=cfg["enabled"]
            return self.health()
        assert api=="/adapt"
        self.adapts+=1
        self.confirm()
        assert cfg["steps"]==4 and cfg["sup_count"]==8 and cfg["anchor_count"]==4
        assert not cfg["include_policy_tail"] and not cfg["accumulate"] and not cfg["reset_lora"]
        assert cfg["lr"]==5e-5 and cfg["anchor_weight"]==2.0
        ds=cfg["rescue_dirs"]
        assert len(ds)==self.count+1
        items,stats=collect(None,ds,stride=cfg["stride"],min_chunk_len=cfg["min_chunk_len"])
        assert items
        assert ds[0]==str(o.P03) and len(ds) in (2,3)
        assert sum(x["key"][0]==str(o.P03) for x in items)==70
        for item in items:
            if item["key"][0]!=str(o.P03):
                assert item["key"][0] in ds[1:] and 12<=item["key"][1]<37
        self.count+=1
        self.pool=len(ds)
        self.enabled=True
        if self.case=="lost_reply":
            raise TimeoutError("uncertain")
        target=o.ADAPTERS/(cfg["save_tag"]+".pt")
        with zipfile.ZipFile(target,"x") as z:
            z.writestr("count",str(self.count))
        return dict(cfg,**self.health(),num_rescue_dirs=len(ds),num_rescue_samples=len(items),
                    loss_first_5=0.1,loss_last_5=0.09,train_s=9.9,saved_path=str(target))

    def infer(self,q,a,b,prompt,use_monitor):
        if self.case=="network_error":
            raise RuntimeError("simulated inference failure")
        self.calls+=1
        self.confirm()
        mon=dict(metric="max_stall",alpha=0.1,threshold=6,alarm=True,score=10.0,progress=0.5,ema=0.3)
        return np.tile(q,(20,1)),10.0,11.0,mon if use_monitor else None

    def monitor_reset(self,metric,alpha):
        return dict(metric=metric,alpha=alpha,threshold=6)

    def monitor_end_episode(self):
        pass


def test(case):
    wires = {}
    original = h.hardware

    def fake_hardware(out):
        robot, leader = original(out)
        robot.cameras = dict(front=Cam(), wrist=Cam())
        return robot, leader

    def fake_connect(bus):
        w = Wire(bus, case)
        wires[w.leader] = w
        bus._serial = w

    class TTY:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def flush(self):
            pass

        def wait_key(self, keys, *a):
            if keys=="nx" and case=="resume" and client.count==2 and not resumed:
                return "x"
            return {"nx":"n","bx":"x" if case=="no_home" else "b",
                    "uk":"k" if case=="skip" else "u","yn":"n" if case=="full_demo" else "y",
                    "sfa":"a" if case=="abort" else "f" if case=="fail" else "s"}[keys]

        def poll_key(self):
            b = wires[False].bus
            if case == "auto" and b.step==12: return "q"
            if case == "no_human":
                return None
            if b.phase == "pre" and b.step == 12:
                return "h"
            if b.phase == "align":
                return "q" if case == "cancel" else "g"
            if b.phase == "human" and b.step == 37:
                return "r"
            if b.phase == "post" and b.step == 49:
                return "h" if case == "again" else "q"
            return None

    def check_start(session, i, q, im):
        session.observed = dict(ok=True)
        return True

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(h, "hardware", fake_hardware),
        patch.object(NexArmMotorsBus, "connect", fake_connect),
        patch.object(s, "CbreakTerminal", TTY),
        patch.object(h,"HUMAN_LIMIT",20 if case=="timeout" else 300),
        patch.object(base.Session, "check_start", check_start),
        patch("time.sleep", lambda t: None),
        patch("signal.signal", lambda *a: None),
        patch.object(h, "POLICY_LIMIT", 40),
    ):
        root = Path(tmp)
        client=Client(case)
        resumed=False
        o.ADAPTERS=root
        o.write_once=client.write
        updates=[o.seed()]
        o.activate(client,updates)
        assert client.count==1 and client.enabled and client.pool==0
        out = root / "session_1"
        out.mkdir()
        try:
            run.live(out,o.plan(),client,updates)
            if case=="resume":
                assert len(updates)==2
                o.disable(client)
                remaining,updates=o.history(root)
                resumed=True
                o.activate(client,updates)
                assert client.count==2 and client.pool==0
                out=root/"session_2"
                out.mkdir()
                run.live(out,remaining,client,updates)
        except RuntimeError as exc:
            assert case == "network_error" and str(exc) == "simulated inference failure"
            assert wires[False].bus.tripped
            assert not any(b[4] == 97 for b in wires[False].tx)
        except SystemExit as exc:
            assert case in ["persistent", "bad_leader", "static"] and "反馈异常" in str(exc), exc
            assert wires[False].bus.tripped
            assert not list(out.glob("*/meta.json"))
            assert not any(b[4] == 68 and b[5] == 0 for b in wires[False].tx)
            assert not any(
                json.loads(l)["phase"] == "home_begin"
                for l in (out / "feedback.jsonl").read_text().splitlines()
            )
            if case == "persistent":
                assert wires[False].tx[-3:] == [f.QUERY] * 3
            if case == "static":
                assert not any(b[4] == 97 for b in wires[False].tx)
        else:
            assert case not in ["persistent", "bad_leader", "static"]
            o.disable(client)
            assert not client.enabled
            if case=="lost_reply":
                assert client.adapts==1
                try:
                    o.history(root)
                except SystemExit as exc:
                    assert "未确认更新" in str(exc)
                    return
                raise AssertionError("should block duplicate update")
            pending,done=o.history(root,True)
            total=len(list(root.glob("session_*/*/meta.json")))
            learns=case in ("ok","leader_debug","resume")
            assert len(done)-1==client.adapts==(2 if learns else 0),(case,len(done),client.adapts,total)
            assert total==(1 if case in ["once","abort","no_home"] else 2 if learns else 3),total
            for mp in sorted(root.glob("session_*/*/meta.json")):
                meta=o.read(mp)
                assert meta["added_to_rescue_pool"]==learns
                assert meta["feedback_recoveries"]==int(case=="once")
                assert meta["frames_saved"]==meta["steps_executed"] and not meta["frame_writer_error"]
                assert meta["autonomous_success"]==(case=="auto")
                assert meta["update_count"]==(meta["trial"] if learns else 1)
                rows=[json.loads(l) for l in (mp.parent/"trajectory.jsonl").read_text().splitlines()]
                assert all(r["step"]==i and r["state"][4]!=544 for i,r in enumerate(rows))
                if case not in ("cancel","no_human","auto","timeout","unsynced"):
                    assert [r["phase"] for r in rows]==["pre"]*12+["human"]*25+["post"]*12
                    assert meta["human_steps"]==25 and meta["post_first"]==37
                elif case=="unsynced":
                    assert meta["end_reason"]=="unsynced_return"
                elif case=="timeout":
                    assert meta["end_reason"]=="human_timeout"
                else:
                    assert not meta["human_steps"]
        assert not any(w.is_open for w in wires.values())
        assert all(b[4] == 96 or (b[4] == 98 and b[5] == 0) for b in wires[True].tx)
        if case == "leader_debug":
            assert wires[True].injected == 2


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
            bus._serial = w = Wire(bus, "ok")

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


def test_transport():
    # Test the actual client at the HTTP response boundary. No socket is opened.
    from unittest.mock import Mock
    c=s.PolicyHTTPClient(s.DEFAULT_SERVER_URL)
    obs=np.zeros((3,4,3),np.uint8)
    for count,enabled,actual,valid in [(0,False,0,True),(1,True,1,True),(2,True,2,True),
                                         (2,False,2,False),(2,True,1,False),(0,True,0,False)]:
        c.expected_count=count
        c.conn=Mock()
        res=c.conn.getresponse.return_value
        res.status=200
        res.read.return_value=json.dumps(dict(adapter_enabled=enabled,update_count=actual,
                                          actions=np.zeros((20,6)).tolist(),infer_ms=1.0)).encode()
        try:
            c.infer(s.DEFAULT_HOME_POSE,obs,obs,s.DEFAULT_PROMPT)
        except RuntimeError as e:
            assert not valid and "权重" in str(e)
        else:
            assert valid
    c.close()
    print("PASS HTTP response Base, U01, U02 and stale/mismatched weights")

if __name__ == "__main__":
    with patch("http.client.HTTPConnection", reject), patch("subprocess.run", reject):
        test_transport()
        for case in (
            "ok","skip","abort","auto","resume","timeout","no_home","fail","lost_reply","unsynced",
            "once",
            "persistent",
            "static",
            "bad_leader",
            "no_human",
            "again",
            "cancel",
            "full_demo",
            "network_error",
            "leader_debug",
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                test(case)
            print("PASS", case)
        test_torque_settle()
        pilot=base.ROOT/"outputs/handoff_frozen_1342_20261214/session_20261214_164113_112072"
        for p in ["P03","P08","P01"]:
            ep=pilot/("trial_"+p)
            m=o.read(ep/"meta.json")
            rows=[json.loads(l) for l in (ep/"trajectory.jsonl").read_text().splitlines()]
            decision,quality=o.inspect_human(ep,m,rows)
            assert decision==("review_repeats" if p=="P01" else "eligible")
            items,_=collect(None,[str(ep)],stride=2,min_chunk_len=5)
            assert len(items)==quality["windows"]
            print("PASS",p,decision,quality)
        ep=o.P03.parent/"trial_P08"
        m=o.read(ep/"meta.json")
        rows=[json.loads(l) for l in (ep/"trajectory.jsonl").read_text().splitlines()]
        decision,quality=o.inspect_human(ep,m,rows)
        assert decision=="eligible" and quality["kept_first"]==115 and quality["kept_last"]==245
        assert quality["front_duplicates"]==2 and quality["front_kept_duplicates"]==0
        items,_=collect(None,[str(ep)],stride=2,min_chunk_len=5)
        assert len(items)==quality["windows"]==64 and items[0]["key"][1]==115 and items[-1]["key"][1]==241
        for k in ("front_frame","wrist_frame"):
            for idx in (115,150,245):
                copy=[dict(x) for x in rows];copy[idx][k]=rows[idx-1][k]
                assert o.inspect_human(ep,m,copy)[0]=="review_repeats"
        print("PASS original P08 trim, both cameras, retained duplicates and boundary checks")
        print("PASS frozen U01 + P03 only, U02/U03 cumulative, no retroactive update")
        for r in o.plan():
            d=base.ROOT/"outputs/ood_base_only_20261214"
            ep=next(m.parent for m in d.glob("*/*/meta.json") if o.read(m)["point"]==r["point"] and o.read(m)["outcome"]=="fail")
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                assert base.Session(Path(tmp),[r]).check_start(1,s.DEFAULT_HOME_POSE,cv2.imread(str(ep/"frames/front_00000.jpg")))
            print("PASS view",r["point"])
        replay()
        print("PASS archived 6000 position samples, synthetic packet encoding, rejected P04 and P09")
