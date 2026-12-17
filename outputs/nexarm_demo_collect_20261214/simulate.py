"""Offline unit and end-to-end simulation tests for nexarm_demo_collect_20261214."""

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

import base as b
import feedback as f
import run
import support as s
import teleop as t
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus


def pkt(q):
    return f.build_frame(255, 96, f.struct.pack("<6h", *map(int, q)))


class Wire:
    def __init__(self, bus, case):
        self.is_open = True
        self.bus = bus
        self.tx = []
        self.case = case
        self.leader = isinstance(bus, t.LeaderBus)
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
        if frame == f.QUERY:
            q = [1902, 2624, 1795, 1468, 2107, 1360] if self.leader else s.DEFAULT_HOME_POSE.copy()
            if self.leader:
                if self.case == "bad_leader" and self.bus.phase == "human":
                    q[4] = 544
                elif self.case == "leader_debug":
                    if self.bus.phase == "align" and self.injected == 0:
                        self.injected += 1
                        self.buf = b"[POS] 2058 2691 1685 1438 2082 1713\r\n" + pkt(q)
                        return len(frame)
                    if self.bus.phase == "human" and self.injected == 1:
                        self.injected += 1
                        self.buf = b"[POS] 2058 2691 1685 1438 2082 1713"
                        return len(frame)
            elif (
                self.bus.phase == "human"
                and self.bus.step == 1
                and (self.case == "persistent" or (self.case == "once" and not self.injected))
            ):
                self.injected += 1
                q = [2067, 1447, 1559, 16385, 544, 8192]
            self.buf = pkt(q)
        return len(frame)


class FakeCam:
    is_connected = False

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def read_latest(self):
        return np.zeros((16, 20, 3), np.uint8)


class FakeClient:
    def __init__(self, *a, **kw):
        pass

    def health(self):
        return dict(b.BASE_EXPECTED, update_count=11)

    def close(self):
        pass


def make_demo_rows(grasp_j4=1450, min_j3=1640, pause_steps=5, close_step=15, include_close=True):
    rows = []
    approach_end = max(1, close_step - pause_steps)
    total_steps = max(60, close_step + 25)
    release_step = close_step + 20
    for i in range(total_steps):
        frac_app = min(1.0, i / approach_end)
        j1 = 2067 + frac_app * (2200 - 2067)
        j3 = 1559 + frac_app * (2105 - 1559)
        j4 = grasp_j4 if i >= approach_end else 1413
        j6 = 1360
        if include_close and close_step <= i < release_step:
            j6 = 2250
            frac = min(1.0, (i - close_step) / 15.0)
            j3 = 2105 - frac * (2105 - min_j3)
        elif include_close and i >= release_step:
            j6 = 1360
            j3 = min_j3 + 50
        st = [j1, 1400.0, j3, float(j4), 2080.0, float(j6)]
        rows.append(
            dict(
                step=i,
                t_rel_s=round(i * 0.05, 4),
                live=True,
                phase="human",
                control_mode="human",
                state=st,
                safe_act=st,
                bounds_clipped=False,
                rate_clipped=False,
                front_frame=f"frames/front_{i:05d}.jpg",
                wrist_frame=f"frames/wrist_{i:05d}.jpg",
            )
        )
    return rows


def test_analyze_demo():
    clean = t.analyze_demo(make_demo_rows(grasp_j4=1450, min_j3=1640, pause_steps=5))
    assert clean["clean_hint"] is True and not clean["warnings"], clean
    assert clean["first_close_step"] == 15 and clean["pull_min_j3"] == 1640.0

    bad = t.analyze_demo(make_demo_rows(grasp_j4=1530, min_j3=1850, pause_steps=45, close_step=60))
    assert bad["clean_hint"] is False and len(bad["warnings"]) == 3, bad

    noclose = t.analyze_demo(make_demo_rows(include_close=False))
    assert noclose["clean_hint"] is False and "未检测到夹爪闭合" in noclose["warnings"][0], noclose
    print("PASS analyze_demo clean & warning heuristics")


def run_case(case, keys, verify_fn=None):
    with tempfile.TemporaryDirectory() as tmp:
        root_tmp = Path(tmp)
        out = root_tmp / "session_sim"
        out.mkdir()
        it = iter(keys)
        wires = {}
        sleeps = []
        orig_hw = t.hardware

        class Term:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def flush(self):
                pass

            def poll_key(self):
                return next(it)

            def wait_key(self, allowed, stop):
                while True:
                    k = next(it)
                    if k in allowed:
                        return k

        def fake_connect(bus):
            w = Wire(bus, case)
            wires[w.leader] = w
            bus._serial = w

        def mk_hw(folder):
            robot, leader = orig_hw(folder)
            robot.cameras = {"front": FakeCam(), "wrist": FakeCam()}
            return robot, leader

        with (
            patch.object(t, "hardware", mk_hw),
            patch.object(NexArmMotorsBus, "connect", fake_connect),
            patch.object(s, "PolicyHTTPClient", FakeClient),
            patch.object(s, "CbreakTerminal", Term),
            patch.object(
                b.Session,
                "check_start",
                lambda self, row, st, bgr: setattr(self, "observed", dict(ok=True, nearest=row["point"])) or True,
            ),
            patch("time.sleep", lambda dt: sleeps.append(dt)),
            patch("signal.signal", lambda *a: None),
        ):
            order = run.plan()
            err = ""
            try:
                run.live(out, order)
            except SystemExit as exc:
                err = str(exc)
            if verify_fn:
                verify_fn(root_tmp, out, wires, sleeps, err)


def test_cases():
    # 1. Cancel in align leaves clean session; torque_settle confirmed >= 0.15s
    def v_cancel(root_tmp, out, wires, sleeps, err):
        assert not err, err
        assert any(dt >= 0.15 for dt in sleeps), f"missing CMD98 torque settle sleep: {sleeps}"
        assert not list(out.glob("trial_*/meta.json")), "canceled trial should not persist"

    run_case("ok", ["n", "q", "x"], v_cancel)
    print("PASS align cancel + torque_settle >= 0.15s")

    # 2. Discard with [f] then retry same slot and accept with [s]
    def v_retry(root_tmp, out, wires, sleeps, err):
        assert not err, err
        assert not any(w.is_open for w in wires.values())
        assert all(fr[4] == 96 or (fr[4] == 98 and fr[5] == 0) for fr in wires[True].tx)
        metas = sorted(out.glob("trial_*/meta.json"))
        assert len(metas) == 2, f"expected 2 trials (1 discard + 1 accept), got {len(metas)}"
        m0 = json.loads(metas[0].read_text())
        m1 = json.loads(metas[1].read_text())
        assert m0["outcome"] == "fail" and m1["outcome"] == "success"
        assert m0["point"] == m1["point"] == "P08" and m0["rep"] == m1["rep"] == 1
        assert metas[0].parent != metas[1].parent

        tj = [json.loads(l) for l in (metas[1].parent / "trajectory.jsonl").open()]
        assert len(tj) == m1["steps_executed"] == 2
        for row in tj:
            assert row["control_mode"] == "human" and row["phase"] == "human"
            assert len(row["state"]) == 6 and len(row["safe_act"]) == 6
            assert (metas[1].parent / row["front_frame"]).is_file()
            assert (metas[1].parent / row["wrist_frame"]).is_file()
        assert m1["prompt"] == s.DEFAULT_PROMPT

        rem = run.score(root_tmp, save=True)
        summary = json.loads((root_tmp / "summary.json").read_text())
        assert summary["accepted"] == 1 and summary["discarded"] == 1
        assert summary["accepted_dirs"] == [str(metas[1].parent)]
        assert len(rem) == 11 and rem[0]["point"] == "P03" and rem[0]["rep"] == 1

    keys = [
        "n", "g", None, "q", "b", "f",         # discard attempt 1 (slot 1: P08 r1)
        "n", "g", None, None, "q", "b", "s",   # retry slot 1 and accept (2 steps)
        "x",                                    # stop cleanly before slot 2
    ]
    run_case("ok", keys, v_retry)
    print("PASS discard-then-retry, serve_nexarm schema, and resume scoring")

    # 3. Leader [POS] ASCII debug + framing recovery works cleanly
    def v_debug(root_tmp, out, wires, sleeps, err):
        assert not err, err
        assert wires[True].injected == 2

    run_case("leader_debug", ["n", "g", None, "q", "b", "s", "x"], v_debug)
    print("PASS leader_debug [POS] recovery")

    # 4. Bad leader J5=544 trips safely without disabling leader
    def v_bad_leader(root_tmp, out, wires, sleeps, err):
        assert "反馈异常" in err, err
        assert wires[False].bus.tripped
        assert not any(fr[4] == 68 and fr[5] == 0 for fr in wires[False].tx)

    run_case("bad_leader", ["n", "g", None, "q"], v_bad_leader)
    print("PASS bad_leader strict fault")

    # 5. Persistent follower fault stops cleanly without auto-homing
    def v_persist(root_tmp, out, wires, sleeps, err):
        assert "反馈异常" in err, err
        assert wires[False].bus.tripped
        assert not any(
            json.loads(l)["phase"] == "home_begin"
            for l in (out / "feedback.jsonl").read_text().splitlines()
        )

    run_case("persistent", ["n", "g", None, None], v_persist)
    print("PASS persistent follower fault")


if __name__ == "__main__":
    assert len(run.plan()) == 12
    test_analyze_demo()
    test_cases()
    print("ALL SIMULATE TESTS PASS")
