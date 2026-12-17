"""Pure leader-follower teleoperation episode recorder for clean OOD demonstrations."""

from pathlib import Path
import json
import time
import numpy as np
import support as s
from lerobot.robots.nexarm_follower import NexArmFollowerConfig
from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig
from feedback import FeedbackBus, FeedbackFollower, HEADER, near, parse_position
from lerobot.teleoperators.nexarm_leader import NexArmLeader, NexArmLeaderConfig

HUMAN_LIMIT = 800  # 40 seconds at 20 Hz
DT = 1 / 20


def check_stop(stop):
    if stop["flag"]:
        raise KeyboardInterrupt


def hardware(folder):
    cfg = NexArmFollowerConfig(
        port="/dev/nexarm_follower",
        baudrate=1_000_000,
        id="nexarm_follower",
        disable_torque_on_disconnect=True,
        motion_acc=100,
        motion_speed=1500,
        cameras={
            k: OpenCVCameraConfig(
                index_or_path=Path("/dev/cam_" + cam),
                width=640,
                height=480,
                fps=30,
                fourcc=fmt,
                color_mode=ColorMode.RGB,
            )
            for k, cam, fmt in [("front", "third", "MJPG"), ("wrist", "wrist", "YUYV")]
        },
    )
    leader = NexArmLeader(NexArmLeaderConfig(port="/dev/nexarm_leader", baudrate=1_000_000))
    (folder / "leader").mkdir(parents=True, exist_ok=True)
    leader.bus = LeaderBus(leader.config, folder / "leader", [6] * 6, [4089] * 6)
    return FeedbackFollower(cfg, folder, s.SAFE_MIN, s.SAFE_MAX), leader


class LeaderBus(FeedbackBus):
    """Scan incoming leader bytes for valid CMD96 frames past ASCII debug prints."""

    def _read_reply(self, timeout):
        ser = self._serial
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while True:
            avail = ser.in_waiting
            if avail:
                buf.extend(ser.read(avail))
            elif not buf:
                chunk = ser.read(18)
                if chunk:
                    buf.extend(chunk)
            pos = 0
            while True:
                idx = buf.find(HEADER, pos)
                if idx < 0 or len(buf) - idx < 18:
                    break
                cand = bytes(buf[idx : idx + 18])
                try:
                    parse_position(cand)
                except ValueError:
                    pos = idx + 1
                    continue
                self.raw = cand
                return None
            if time.monotonic() >= deadline:
                self.raw = bytes(buf[:256])
                return None
            if not avail:
                time.sleep(0.002)

    def _sample_clean(self, purpose, retries=3):
        for attempt in range(retries):
            q = self.sample(purpose if attempt == 0 else f"{purpose}_retry{attempt}")
            if q is not None:
                return q
            try:
                parse_position(self.raw)
            except ValueError:
                if attempt < retries - 1:
                    time.sleep(0.005)
                    continue
            return None
        return None

    def read_positions(self, retries=3, *, confirm=False):
        q = self._sample_clean("leader", retries=retries)
        if q is None or q[4] == 544:
            self.fault("主臂反馈异常")
        if self.last is None or confirm:
            time.sleep(0.006)
            b = self._sample_clean("leader_confirm", retries=retries)
            if b is None or b[4] == 544 or not near(q, b, 30, 60):
                self.fault("主臂两次读数不一致")
            q = b
        self.last = q
        return list(q)


def analyze_demo(rows):
    """Compute handle-alignment, wrist-pitch, and drawer-pull quality signals for quick operator review."""
    steps = len(rows)
    if not rows:
        return dict(
            steps=0,
            duration_s=0.0,
            max_j6=0.0,
            first_close_step=None,
            grasp_pose=None,
            open_near_handle_steps=0,
            pull_min_j3=None,
            pull_delta_j3=None,
            warnings=["空轨迹"],
            clean_hint=False,
        )

    states = [r["state"] for r in rows]
    duration_s = round(float(rows[-1].get("t_rel_s", (steps - 1) * DT)), 2)
    max_j6 = round(float(max(st[5] for st in states)), 1)
    first_close_step = next((i for i, st in enumerate(states) if st[5] > 1900), None)
    grasp_pose = [int(round(v)) for v in states[first_close_step]] if first_close_step is not None else None

    pre_end = first_close_step if first_close_step is not None else steps
    open_near_handle_steps = sum(
        1
        for st in states[:pre_end]
        if 2170 <= st[0] <= 2230 and st[2] >= 2050 and st[5] < 1700
    )

    warnings = []
    pull_min_j3 = None
    pull_delta_j3 = None
    if first_close_step is None:
        warnings.append("未检测到夹爪闭合(J6>1900)")
    else:
        limit = min(steps, first_close_step + 220)
        end_k = limit
        for k in range(first_close_step + 5, limit):
            if states[k][5] < 1600:
                end_k = k
                break
        min_j3 = min(states[k][2] for k in range(first_close_step, end_k))
        pull_min_j3 = round(float(min_j3), 1)
        pull_delta_j3 = round(float(states[first_close_step][2] - min_j3), 1)
        if pull_min_j3 > 1750 or pull_delta_j3 < 280:
            warnings.append(f"拉屉偏浅(min J3={pull_min_j3:.0f}, ΔJ3={pull_delta_j3:.0f})")
        if grasp_pose[3] > 1500:
            warnings.append(f"抓把手时J4偏高({grasp_pose[3]}, 建议≈1450)")
        if open_near_handle_steps > 40:
            warnings.append(f"把手前张爪停顿偏久({open_near_handle_steps}步)")

    return dict(
        steps=steps,
        duration_s=duration_s,
        max_j6=max_j6,
        first_close_step=first_close_step,
        grasp_pose=grasp_pose,
        open_near_handle_steps=open_near_handle_steps,
        pull_min_j3=pull_min_j3,
        pull_delta_j3=pull_delta_j3,
        warnings=warnings,
        clean_hint=(len(warnings) == 0),
    )


class DemoEpisode:
    def __init__(self, robot, leader, term, stop, folder, trial):
        self.robot, self.leader, self.term, self.stop = robot, leader, term, stop
        self.folder = folder
        self.writer = s.FrameWriter(folder / "frames")
        self.rows = []
        self.events = []
        self.since = time.monotonic()
        self.phase = "align"
        self.initial_recoveries = robot.bus.recoveries
        for bus in (robot.bus, leader.bus):
            bus.trial = trial
            bus.step = 0
            bus.phase = "align"

    def clock(self):
        return round(time.monotonic() - self.since, 4)

    def note(self, kind, **kwargs):
        rec = dict(event=kind, step=len(self.rows), t=self.clock(), phase=self.phase, **kwargs)
        self.events.append(rec)
        with (self.folder / "events.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)

    def sync_bus_step(self):
        check_stop(self.stop)
        for b in (self.robot.bus, self.leader.bus):
            b.step = len(self.rows)
            b.phase = self.phase

    def send(self, obs, target, ref, **extra):
        q, front, wrist = obs
        safe, bc, rc = s.apply_safety_filter(target, ref, 120.0, 350.0)
        check_stop(self.stop)
        if self.writer.error or self.writer.dropped:
            raise RuntimeError("录像写入失败")
        self.robot.send_action({f"{key}.pos": float(v) for key, v in zip(s.JOINT_NAMES, safe, strict=True)})
        n = len(self.rows)
        stamp = self.clock()
        self.writer.enqueue(n, front, wrist)
        self.rows.append(
            dict(
                step=n,
                t_rel_s=stamp,
                live=True,
                phase=self.phase,
                control_mode="human",
                state=q.tolist(),
                safe_act=safe.tolist(),
                bounds_clipped=bc,
                rate_clipped=rc,
                front_frame=f"frames/front_{n:05d}.jpg",
                wrist_frame=f"frames/wrist_{n:05d}.jpg",
                **extra,
            )
        )
        return safe

    def read_leader(self):
        a = self.leader.get_action()
        return np.array([a[f"{name}.pos"] for name in s.JOINT_NAMES], np.float32)

    def execute(self):
        try:
            self.phase = "align"
            self.sync_bus_step()
            hold = np.asarray(self.robot.bus.read_positions(confirm=True), np.float32)
            check_stop(self.stop)
            self.robot.send_action({f"{name}.pos": float(v) for name, v in zip(s.JOINT_NAMES, hold, strict=True)})
            self.note("align_begin", hold=hold.tolist())
            self.term.flush()
            self.leader.bus.last = None
            print("等待开始遥操作：把主臂摆到接近从臂 Home 姿态、夹爪微张，准备好后按 [g] 锁定偏移并开始录制；[q] 取消本条。")
            prev_sync = None
            while True:
                self.sync_bus_step()
                lead = self.read_leader()
                pose = self.robot.bus.read_positions()
                if not near(hold, pose, 40, 60):
                    self.robot.bus.fault("准备期间从臂姿态改变")
                grip_ok = bool(abs(float(lead[5]) - float(hold[5])) <= 120.0)
                if grip_ok != prev_sync:
                    if grip_ok:
                        print("[就绪] 主从夹爪开度已对齐，按 [g] 立刻开始。")
                    else:
                        print("[提示] 请微调主臂夹爪靠近从臂开度，便于按 [g] 后立刻同步。")
                    prev_sync = grip_ok
                key = self.term.poll_key()
                if key == "q":
                    self.note("cancel")
                    return "cancel"
                if key == "g":
                    break
                time.sleep(DT)

            offset = hold[:5] - lead[:5]
            latched = bool(abs(float(lead[5]) - float(hold[5])) <= 120.0)
            self.since = time.monotonic()
            self.phase = "human"
            self.note("engaged", offset=offset.tolist(), grip_latched=latched)
            print("录制中（20 Hz，最长 40 秒）：压腕对准把手→干脆闭合→拉足抽屉→抓黄块放入→关屉，空爪略抬离后按 [q] 结束。")
            if not latched:
                print("夹爪尚未同步，先轻开合一下主臂夹爪以触发同步。")

            ref = hold
            for i in range(HUMAN_LIMIT):
                self.sync_bus_step()
                tick = time.monotonic()
                key = self.term.poll_key()
                if key == "q" and i > 0:
                    self.note("human_end")
                    return "human_end"
                if i == 600:
                    print("提示：还剩 10 秒（200 步），准备收尾并按 [q] 结束。")
                elif i == 720:
                    print("提示：还剩 4 秒（80 步），请尽快收尾按 [q] 结束。")
                obs = s.read_valid_observation(self.robot)
                lead = self.read_leader()
                target, ready = s.compute_clutch_target(lead, hold, offset, latched)
                if ready and not latched:
                    print("夹爪已同步。")
                latched = ready
                ref = self.send(
                    obs,
                    target,
                    ref,
                    handoff_mode="clutch",
                    raw_leader=lead.tolist(),
                    clutch_target=target.tolist(),
                    grip_latched=bool(latched),
                )
                time.sleep(max(0, DT - (time.monotonic() - tick)))
            self.note("human_timeout")
            return "human_timeout"
        finally:
            self.writer.close()
            if self.rows:
                with (self.folder / "trajectory.jsonl").open("w") as f:
                    for row in self.rows:
                        print(json.dumps(row), file=f)
                with (self.folder / "events.jsonl").open("w") as f:
                    for row in self.events:
                        print(json.dumps(row), file=f)

    def stats(self):
        return dict(
            human_steps=len(self.rows),
            steps_executed=len(self.rows),
            duration_s=round(float(self.rows[-1]["t_rel_s"]) if self.rows else 0.0, 2),
            bounds_clips=sum(int(r["bounds_clipped"]) for r in self.rows),
            rate_clips=sum(int(r["rate_clipped"]) for r in self.rows),
            frames_saved=self.writer.frames_saved,
            frames_dropped=self.writer.dropped,
            frame_writer_error=str(self.writer.error) if self.writer.error else None,
            quality=analyze_demo(self.rows),
        )
