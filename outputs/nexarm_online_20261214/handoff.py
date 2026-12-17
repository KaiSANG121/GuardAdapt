"""Single opening correction. Only operator keys trigger handoff or return."""

from pathlib import Path
import json
import time
import numpy as np
import support as s
from lerobot.robots.nexarm_follower import NexArmFollowerConfig
from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig
from feedback import FeedbackBus, FeedbackFollower, HEADER, near, parse_position
from lerobot.teleoperators.nexarm_leader import NexArmLeader, NexArmLeaderConfig
from base import need

POLICY_LIMIT = 600  # independent budget for each autonomous phase
HUMAN_LIMIT = 300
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
    (folder / "leader").mkdir()
    leader.bus = LeaderBus(leader.config, folder / "leader", [6] * 6, [4089] * 6)
    return FeedbackFollower(cfg, folder, s.SAFE_MIN, s.SAFE_MAX), leader


class LeaderBus(FeedbackBus):
    """Check raw leader packets before the vendor's position mapping.

    The master ESP32 periodically prints ASCII debug lines (e.g. ``[POS] ...``)
    on the same UART. Scan incoming bytes for a complete, full-checksum CMD96
    frame and retry on framing/timeout glitches while keeping strict faults on
    invalid joint values.
    """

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
            # Retry only framing/timeout glitches (e.g. interleaved [POS] debug text),
            # never retry a full-checksum frame with out-of-range/discontinuous joints.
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


class Episode:
    def __init__(self, robot, leader, client, term, stop, folder, trial):
        self.robot, self.leader, self.client, self.term, self.stop = robot, leader, client, term, stop
        self.folder = folder
        self.writer = s.FrameWriter(folder / "frames")
        self.rows = []
        self.events = []
        self.chunks = []
        self.since = time.monotonic()
        self.phase = "pre"
        self.initial_recoveries = robot.bus.recoveries
        for bus in (robot.bus, leader.bus):
            bus.trial = trial
            bus.step = 0

    def clock(self):
        return round(time.monotonic() - self.since, 4)

    def note(self, kind, **kwargs):
        rec = dict(event=kind, step=len(self.rows), t=self.clock(), phase=self.phase, **kwargs)
        self.events.append(rec)
        with (self.folder / "events.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)

    def step(self):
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
                control_mode="human" if self.phase == "human" else "policy",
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

    def policy(self, phase, initial=None):
        self.phase = phase
        self.client.confirm()
        info = self.client.monitor_reset(metric="max_stall", alpha=0.1)
        need(
            info["metric"] == "max_stall" and info["threshold"] == 6 and info["alpha"] == 0.1, "监控配置不符"
        )
        self.note("policy_begin")
        prev = last = None
        used = 0
        while used < POLICY_LIMIT:
            self.step()
            obs = initial if used == 0 and initial is not None else s.read_valid_observation(self.robot)
            q, front, wrist = obs
            chunk, ms, rtt, mon = self.client.infer(q, front, wrist, s.DEFAULT_PROMPT, use_monitor=True)
            need(mon and mon["metric"] == "max_stall" and mon["threshold"] == 6, "监控输出异常")
            idx = len(self.chunks)
            self.chunks.append(
                dict(
                    step=len(self.rows),
                    phase=phase,
                    chunk_idx=idx,
                    t=self.clock(),
                    infer_ms=ms,
                    rtt_ms=rtt,
                    monitor=mon,
                )
            )
            print(f"[{phase} {used:3d}]", s.format_monitor_line(idx, mon), "仅记录" if mon["alarm"] else "")
            if used == 0:
                need(np.max(np.abs(chunk[0, :5] - q[:5])) <= 350, "首步或交还后预测偏差过大，停止。")
                if phase == "pre":
                    print("2 秒后开始。把手前停滞按 [h]，本局结束按 [q]，急停请用现场装置。")
                    time.sleep(2)
                check_stop(self.stop)
                self.robot.bus.before_first_action(q)
                if phase == "pre":
                    self.since = time.monotonic()
                    self.chunks[0]["t"] = 0.0
                    self.events[0]["t"] = 0.0
            target = s.blend_chunk_boundary(chunk, prev, 10, last, blend_steps=3)
            ref = q.copy()
            for j in range(min(10, POLICY_LIMIT - used)):
                self.step()
                key = self.term.poll_key()
                if key == "q":
                    return "end"
                if key == "h":
                    return (
                        "handoff"
                        if phase == "pre" and used
                        else "extra_request"
                        if phase == "post"
                        else "end"
                    )
                tick = time.monotonic()
                if j:
                    obs = s.read_valid_observation(self.robot)
                detail = dict(chunk_idx=idx, chunk_step=j, raw_pred=chunk[j].tolist())
                if j == 0:
                    detail.update(pred_chunk=chunk.tolist(), monitor=mon, infer_ms=ms, rtt_ms=rtt)
                ref = last = self.send(obs, target[j], ref, **detail)
                used += 1
                time.sleep(max(0, DT - (time.monotonic() - tick)))
            prev = chunk
        return "timeout"

    def manual(self):
        self.phase = "align"
        self.step()
        hold = np.asarray(self.robot.bus.read_positions(confirm=True), np.float32)
        check_stop(self.stop)
        self.robot.send_action({f"{name}.pos": float(v) for name, v in zip(s.JOINT_NAMES, hold, strict=True)})
        self.note("request", hold=hold.tolist())
        self.client.monitor_end_episode()
        self.term.flush()
        self.leader.bus.last = None  # disarmed during policy, reacquire a verified pair
        print("等待接管。主臂姿态靠近从臂，按 [g] 锁定相对偏移。[q] 结束本局。")
        while True:
            self.step()
            lead = self.read_leader()
            pose = self.robot.bus.read_positions()
            if not near(hold, pose, 40, 60):
                self.robot.bus.fault("接管等待期间从臂姿态改变")
            key = self.term.poll_key()
            if key == "q":
                return "cancel"
            if key == "g":
                break
            time.sleep(DT)
        offset = hold[:5] - lead[:5]
        latched = bool(abs(lead[5] - hold[5]) <= 120)
        print("接管中，只纠正开屉。松开把手并留出间隙后按 [r] 交还，[q] 结束。最多 300 步。")
        if not latched:
            print("夹爪尚未同步，等待主臂夹爪靠近从臂开度。")
        self.phase = "human"
        self.note("engaged", offset=offset.tolist())
        ref = hold
        for i in range(HUMAN_LIMIT):
            self.step()
            tick = time.monotonic()
            key = self.term.poll_key()
            if key == "q":
                return "human_end"
            if i in (200, 260):
                print(f"本次人工还剩 {HUMAN_LIMIT - i} 步，留意夹爪是否已脱离把手。")
            if key == "r" and i:
                if not latched:
                    print("夹爪尚未同步，不能交还。本局结束，不更新。")
                    return "unsynced_return"
                self.note("return_request")
                return "resume"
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
        return "human_timeout"

    def read_leader(self):
        a = self.leader.get_action()
        return np.array([a[f"{name}.pos"] for name in s.JOINT_NAMES], np.float32)

    def execute(self, first):
        try:
            reason = self.policy("pre", first)
            if reason == "handoff":
                reason = self.manual()
                if reason == "resume":
                    print("已交还。重新观测，最多 600 步。[q] 结束，[h] 记录需要第二次帮助并结束。")
                    reason = self.policy("post")
            self.note(reason)
            print("本局结束原因", reason)
            if self.phase in ("pre", "post"):
                self.client.monitor_end_episode()
            return reason
        finally:
            self.writer.close()
            for name, rows in [("trajectory", self.rows), ("monitor", self.chunks), ("events", self.events)]:
                with (self.folder / (name + ".jsonl")).open("w") as f:
                    for row in rows:
                        print(json.dumps(row), file=f)

    def stats(self):
        human = [r for r in self.rows if r["phase"] == "human"]
        post = [r for r in self.rows if r["phase"] == "post"]
        times = {e["event"]: e["t"] for e in self.events}
        t0 = times.get("engaged")
        duration = round(times.get("return_request", self.events[-1]["t"]) - t0, 4) if t0 is not None else 0
        return dict(
            human_steps=len(human),
            post_policy_steps=len(post),
            human_seconds=duration,
            request_s=times.get("request"),
            engaged_s=t0,
            return_s=times.get("return_request"),
            human_first=human[0]["step"] if human else None,
            human_last=human[-1]["step"] if human else None,
            post_first=post[0]["step"] if post else None,
            had_handoff=bool(human),
            steps_executed=len(self.rows),
            policy_steps=len(self.rows) - len(human),
            chunks_queried=len(self.chunks),
            monitor_alarms=sum(c["monitor"]["alarm"] for c in self.chunks),
            first_alarm=next((c["step"] for c in self.chunks if c["monitor"]["alarm"]), None),
            bounds_clips=sum(r["bounds_clipped"] for r in self.rows),
            rate_clips=sum(r["rate_clipped"] for r in self.rows),
            frames_saved=self.writer.frames_saved,
            frames_dropped=self.writer.dropped,
            frame_writer_error=str(self.writer.error) if self.writer.error else None,
        )
