"""Operator-initiated corrections. Only explicit keys trigger handoff and return."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait
import json
import time
import numpy as np
import support as s
from lerobot.robots.nexarm_follower import NexArmFollowerConfig
from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig
from feedback import FeedbackBus, FeedbackFollower, HEADER, near, parse_position
from lerobot.teleoperators.nexarm_leader import NexArmLeader, NexArmLeaderConfig
from base import need
from stall import fast_stall, alarm_source

POLICY_LIMIT = 600  # all post-handoff runs share one budget
HUMAN_LIMIT = 900  # 45 seconds at 20 Hz, starting at g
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
        self.alarm_step = None
        self.alarm_kind = None
        self.interventions = []
        self.post_used = 0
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
        # The policy needs both streams live, but only the correction is a demonstration.
        # Keep a boundary image at the first observation of each autonomous phase for review.
        keep = self.phase in ("pre", "human") or (
            self.phase == "post" and n and self.rows[-1]["phase"] == "human"
        )
        if keep:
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
                front_frame=f"frames/front_{n:05d}.jpg" if keep else None,
                wrist_frame=f"frames/wrist_{n:05d}.jpg" if keep else None,
                **extra,
            )
        )
        return safe

    def policy_key(self):
        key = self.term.poll_key()
        if key == "q":
            return "end"
        if key == "h":
            return "handoff"

    @staticmethod
    def grip_hint(lead, hold):
        delta = hold[5]-lead[5]
        if abs(delta) <= 120:
            return "夹爪开度已对齐"
        direction = "合拢" if delta > 0 else "张开"
        return f"主臂夹爪请再{direction}一些（当前 {lead[5]:.0f}，目标 {hold[5]:.0f}）"

    def infer_with_feedback(self, network, obs):
        """Only HTTP runs on the worker. The control thread owns the serial port."""
        bus = self.robot.bus
        pending = network.submit(self.client.infer, *obs, s.DEFAULT_PROMPT, use_monitor=True)
        old_phase = bus.phase
        samples = 0
        try:
            bus.phase = "infer_wait"
            while not wait([pending], timeout=DT).done:
                check_stop(self.stop)
                bus.read_positions()
                samples += 1
            result = pending.result()
            check_stop(self.stop)
            bus.read_positions()
            return result, samples + 1
        finally:
            bus.phase = old_phase

    def settle_feedback(self, steps=10):
        """Track servo settle at 20 Hz after final command so post-episode gripper open never false-trips home_begin."""
        bus = self.robot.bus
        if bus.tripped or not self.rows:
            return
        old_phase = bus.phase
        try:
            bus.phase = "settle"
            prev = None
            for _ in range(steps):
                check_stop(self.stop)
                time.sleep(DT)
                q = bus.read_positions()
                if prev is not None and near(q, prev, 15, 25):
                    break
                prev = q
        finally:
            bus.phase = old_phase

    def policy(self, phase, initial=None, *, network=None):
        self.phase = phase
        self.client.confirm()
        info = self.client.monitor_reset(metric="max_stall", alpha=0.1)
        need(
            info["metric"] == "max_stall" and info["threshold"] == 6 and info["alpha"] == 0.1, "监控配置不符"
        )
        self.note("policy_begin")
        prev = last = None
        used = 0
        notified = False
        budget = POLICY_LIMIT if phase == "pre" else POLICY_LIMIT - self.post_used
        while used < budget:
            self.step()
            if used:
                action = self.policy_key()
                if action:
                    return action
            obs = initial if used == 0 and initial is not None else s.read_valid_observation(self.robot)
            q, front, wrist = obs
            if used and network is not None:
                (chunk, ms, rtt, mon), samples = self.infer_with_feedback(network, obs)
            else:
                chunk, ms, rtt, mon = self.client.infer(q, front, wrist, s.DEFAULT_PROMPT, use_monitor=True)
                samples = 0
            need(mon and mon["metric"] == "max_stall" and mon["threshold"] == 6, "监控输出异常")
            idx = len(self.chunks)
            fast = fast_stall(self.rows, self.chunks, q, mon) if phase == "pre" else None
            source = alarm_source(mon, fast)
            self.chunks.append(
                dict(
                    step=len(self.rows),
                    phase=phase,
                    chunk_idx=idx,
                    t=self.clock(),
                    infer_ms=ms,
                    rtt_ms=rtt,
                    infer_feedback_reads=samples,
                    monitor=mon,
                    fast_stall=fast,
                    handoff_alarm=source,
                )
            )
            if not notified and source:
                notified = True
                if phase == "pre":
                    self.alarm_step = len(self.rows)
                    self.alarm_kind = source
                self.note("alarm_available" if phase=="pre" else "post_alarm_available",
                          chunk_idx=idx, source=source, fast_stall=fast)
                label = {"fast_stall":"快速停滞","grip_stall":"夹爪动作但进展慢","max_stall":"原监控"}[source]
                print(f"\a【{label}报警】策略仍在运行。确认需要帮助才按 [h]，正常推进就继续观察。", flush=True)
            hint = "[h] 随时接管  [q] 结束"
            print(f"[{phase} {used:3d}]", s.format_monitor_line(idx, mon).replace("alarm=", "原报警="), hint)
            if used == 0:
                need(np.max(np.abs(chunk[0, :5] - q[:5])) <= 350, "首步或交还后预测偏差过大，停止。")
                if phase == "pre":
                    print("2 秒后开始。发现问题随时按 [h]，不用等报警。[q] 结束本局，急停请用现场装置。")
                    time.sleep(2)
                check_stop(self.stop)
                self.robot.bus.before_first_action(q)
                if phase == "pre":
                    self.since = time.monotonic()
                    self.chunks[0]["t"] = 0.0
                    self.events[0]["t"] = 0.0
            target = s.blend_chunk_boundary(chunk, prev, 10, last, blend_steps=3)
            ref = q.copy()
            for j in range(min(10, budget - used)):
                self.step()
                action = self.policy_key()
                if action:
                    return action
                tick = time.monotonic()
                if j:
                    obs = s.read_valid_observation(self.robot)
                detail = dict(chunk_idx=idx, chunk_step=j, raw_pred=chunk[j].tolist())
                if j == 0:
                    detail.update(pred_chunk=chunk.tolist(), monitor=mon, infer_ms=ms, rtt_ms=rtt)
                ref = last = self.send(obs, target[j], ref, **detail)
                used += 1
                if phase == "post":
                    self.post_used += 1
                time.sleep(max(0, DT - (time.monotonic() - tick)))
            prev = chunk
        return "timeout"

    def manual(self):
        source = "repeat" if self.phase == "post" else "operator" if self.alarm_step is None else "after_alarm"
        self.phase = "align"
        self.step()
        hold = np.asarray(self.robot.bus.read_positions(confirm=True), np.float32)
        check_stop(self.stop)
        self.robot.send_action({f"{name}.pos": float(v) for name, v in zip(s.JOINT_NAMES, hold, strict=True)})
        self.note("request", hold=hold.tolist(), source=source)
        requested = self.events[-1]["t"]
        self.client.monitor_end_episode()
        self.term.flush()
        self.leader.bus.last = None  # disarmed during policy, reacquire a verified pair
        print("等待接管。对齐主臂姿态和夹爪开度。按 [g] 后才开始跟随，锁定相对偏移。[q] 结束本局。")
        last_hint = None
        next_hint = 0
        while True:
            self.step()
            lead = self.read_leader()
            pose = self.robot.bus.read_positions()
            if not near(hold, pose, 40, 60):
                self.robot.bus.fault("接管等待期间从臂姿态改变")
            hint = self.grip_hint(lead, hold)
            if hint!=last_hint and time.monotonic()>=next_hint:
                print(hint, "· [g] 开始跟随")
                last_hint = hint
                next_hint = time.monotonic()+0.7
            key = self.term.poll_key()
            if key == "q":
                return "cancel"
            if key == "g":
                break
            time.sleep(DT)
        offset = hold[:5] - lead[:5]
        latched = bool(abs(lead[5] - hold[5]) <= 120)
        print(f"开始跟随，约 {HUMAN_LIMIT*DT:.0f} 秒。夹爪同步、无牵挂后 [r] 交还。[q] 结束。")
        if latched:
            print("夹爪已同步。")
        else:
            print("夹爪尚未同步。", self.grip_hint(lead, hold))
        self.phase = "human"
        number = len(self.interventions)+1
        self.note("engaged", offset=offset.tolist(), intervention=number)
        part = dict(intervention=number, request_source=source, request_s=requested,
                    engaged_s=self.events[-1]["t"], human_first=len(self.rows), return_s=None)
        self.interventions.append(part)
        ref = hold
        for i in range(HUMAN_LIMIT):
            self.step()
            tick = time.monotonic()
            key = self.term.poll_key()
            if key == "q":
                return "human_end"
            if HUMAN_LIMIT-i in (400, 200, 100):
                print(f"跟随还剩约 {(HUMAN_LIMIT-i)*DT:.0f} 秒。超时停止本局，不自动交还。")
            if key == "r":
                if not i:
                    print("尚无人控动作，仍在跟随。稍后再按 [r]，或 [q] 结束。")
                elif not latched:
                    print(f"夹爪尚未同步，仍在跟随。主臂开度调到 {hold[5]:.0f} 附近，同步后再按 [r]。")
                    self.note("return_wait_sync")
                else:
                    self.note("return_request")
                    part["return_s"] = self.events[-1]["t"]
                    return "resume"
            obs = s.read_valid_observation(self.robot)
            lead = self.read_leader()
            target, ready = s.compute_clutch_target(lead, hold, offset, latched)
            if ready and not latched:
                print("夹爪已同步。")
            elif not ready and i and i%40==0:
                print("跟随中，夹爪尚未同步。", self.grip_hint(lead, hold))
            latched = ready
            ref = self.send(
                obs,
                target,
                ref,
                handoff_mode="clutch",
                intervention=number,
                raw_leader=lead.tolist(),
                clutch_target=target.tolist(),
                grip_latched=bool(latched),
            )
            time.sleep(max(0, DT - (time.monotonic() - tick)))
        print("跟随时间已到，结束本局。当前记录已保留，未自动交还。")
        return "human_timeout"

    def read_leader(self):
        a = self.leader.get_action()
        return np.array([a[f"{name}.pos"] for name in s.JOINT_NAMES], np.float32)

    def execute(self, first):
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-http") as network:
                reason = self.policy("pre", first, network=network)
                while reason == "handoff":
                    reason = self.manual()
                    if self.phase == "human":
                        part = self.interventions[-1]
                        count = len(self.rows)-part["human_first"]
                        if count:
                            part.update(human_last=len(self.rows)-1, human_steps=count,
                                        human_seconds=round((part["return_s"] or self.clock())-part["engaged_s"],4))
                        else:
                            self.interventions.pop()
                    if reason == "resume":
                        print(f"已交还。重新观测，自主还剩 {POLICY_LIMIT-self.post_used} 步。[h] 可再次接管，[q] 结束。")
                        reason = self.policy("post", network=network)
            self.note(reason)
            print("本局结束原因", reason)
            if self.phase in ("pre", "post"):
                self.client.monitor_end_episode()
            self.settle_feedback()
            return reason
        finally:
            self.writer.close()
            for name, rows in [("rollout", self.rows), ("monitor", self.chunks), ("events", self.events)]:
                with (self.folder / (name + ".jsonl")).open("w") as f:
                    for row in rows:
                        print(json.dumps(row), file=f)

    def stats(self):
        human = [r for r in self.rows if r["phase"] == "human"]
        post = [r for r in self.rows if r["phase"] == "post"]
        times = {e["event"]: e["t"] for e in reversed(self.events)}
        for part in self.interventions:
            end = part["human_last"]+1
            part["post_first"] = end if end < len(self.rows) and self.rows[end]["phase"]=="post" else None
        selected = self.interventions[0] if human else dict(
            intervention=None, request_source=None, request_s=times.get("request"),
            engaged_s=times.get("engaged"), return_s=None, human_first=None,
            human_last=None, human_steps=0, human_seconds=0, post_first=None)
        return dict(
            **selected, interventions=self.interventions, total_human_steps=len(human),
            pre_alarm_step=self.alarm_step,
            pre_alarm_source=self.alarm_kind,
            pre_alarm_s=times.get("alarm_available"),
            server_first_alarm=next((c["step"] for c in self.chunks if c["monitor"]["alarm"]), None),
            post_policy_steps=len(post),
            had_handoff=bool(human),
            steps_executed=len(self.rows),
            policy_steps=len(self.rows) - len(human),
            chunks_queried=len(self.chunks),
            monitor_alarms=sum(c["monitor"]["alarm"] for c in self.chunks),
            first_alarm=self.alarm_step,
            bounds_clips=sum(r["bounds_clipped"] for r in self.rows),
            rate_clips=sum(r["rate_clipped"] for r in self.rows),
            frames_expected=sum(r["front_frame"] is not None for r in self.rows),
            frames_saved=self.writer.frames_saved,
            frames_dropped=self.writer.dropped,
            frame_writer_error=str(self.writer.error) if self.writer.error else None,
        )
