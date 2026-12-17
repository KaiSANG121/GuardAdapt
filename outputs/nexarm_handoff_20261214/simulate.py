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
            q = [1902, 2624, 1795, 1468, 2107, 1600] if self.leader else s.DEFAULT_HOME_POSE.copy()
            if self.leader:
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
            self.buf = pkt(q)
        return len(frame)


class Cam:
    is_connected = False

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def read_latest(self):
        return np.zeros((12, 16, 3), np.uint8)


class TestHTTP:
    def __init__(self, *args):
        self.expected_count = 1

    def close(self):
        pass

    def health(self):
        return dict(base.BASE_EXPECTED, update_count=1)

    def infer(self, q, a, b, prompt, use_monitor):
        assert use_monitor and q[4] != 544
        # Every chunk raises an alarm. Only the simulated human key can switch control.
        mon = dict(metric="max_stall", alpha=0.1, threshold=6, alarm=True, score=10.0, progress=0.5, ema=0.3)
        return np.tile(q, (20, 1)), 10.0, 11.0, mon

    def monitor_reset(self, metric, alpha):
        return dict(metric=metric, alpha=alpha, threshold=6)

    def monitor_end_episode(self):
        pass


def test(case):
    wires = {}
    original = h.hardware

    class Client(TestHTTP):
        def infer(self, *args, **kwargs):
            if case == "network_error":
                raise RuntimeError("simulated inference failure")
            return super().infer(*args, **kwargs)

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
            return {"nx": "n", "bx": "b", "yn": "n" if case == "full_demo" else "y", "sfa": "s"}[keys]

        def poll_key(self):
            b = wires[False].bus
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
        patch.object(s, "PolicyHTTPClient", Client),
        patch.object(base.Session, "check_start", check_start),
        patch("time.sleep", lambda t: None),
        patch("signal.signal", lambda *a: None),
        patch.object(h, "POLICY_LIMIT", 40),
    ):
        root = Path(tmp)
        out = root / "session_1"
        out.mkdir()
        try:
            run.live(out, run.plan(), 1)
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
            pending = run.score(root, True)
            assert len(pending) == (2 if case == "once" else 0)
            assert len(list(out.glob("*/meta.json"))) == 3 - len(pending)
            for mp in out.glob("*/meta.json"):
                meta = json.loads(mp.read_text())
                assert meta["single_success"] == (case in ["ok", "once", "leader_debug"])
                assert not meta["added_to_rescue_pool"] and meta["feedback_recoveries"] == int(case == "once")
                assert meta["frames_saved"] == meta["steps_executed"] and not meta["frame_writer_error"]
                rows = [json.loads(l) for l in (mp.parent / "trajectory.jsonl").read_text().splitlines()]
                assert all(r["step"] == i and r["state"][4] != 544 for i, r in enumerate(rows))
                if case not in ["cancel", "no_human"]:
                    assert [r["phase"] for r in rows] == ["pre"] * 12 + ["human"] * 25 + ["post"] * 12
                    assert meta["human_steps"] == 25 and meta["post_first"] == 37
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


if __name__ == "__main__":
    with patch("http.client.HTTPConnection", reject), patch("subprocess.run", reject):
        for case in (
            "ok",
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
        replay()
        print("PASS archived 6000 position samples, synthetic packet encoding, rejected P04 and P09")
