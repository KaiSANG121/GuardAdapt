"""Frozen follower-only rollout, one 600-step budget, no rescue or update."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait
import json
import time
import numpy as np
import support as s
from lerobot.robots.nexarm_follower import NexArmFollowerConfig
from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig
from feedback import FeedbackFollower, near
from base import need

POLICY_LIMIT = 600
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
    return FeedbackFollower(cfg, folder, s.SAFE_MIN, s.SAFE_MAX)


class Episode:
    def __init__(self, robot, client, term, stop, folder, trial):
        self.robot, self.client, self.term, self.stop = robot, client, term, stop
        self.folder = folder
        self.writer = s.FrameWriter(folder / "frames")
        self.rows = []
        self.events = []
        self.chunks = []
        self.since = time.monotonic()
        self.phase = "pre"
        self.initial_recoveries = robot.bus.recoveries
        robot.bus.trial = trial
        robot.bus.step = 0

    def clock(self):
        return round(time.monotonic() - self.since, 4)

    def note(self, kind, **kwargs):
        rec = dict(event=kind, step=len(self.rows), t=self.clock(), phase=self.phase, **kwargs)
        self.events.append(rec)
        with (self.folder / "events.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)

    def step(self):
        check_stop(self.stop)
        self.robot.bus.step = len(self.rows)
        self.robot.bus.phase = self.phase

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
                control_mode="policy",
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

    def infer_with_feedback(self, network, obs):
        """Only HTTP runs on the worker. The control thread owns the serial port."""
        bus = self.robot.bus
        pending = network.submit(self.client.infer, *obs, s.DEFAULT_PROMPT, use_monitor=True)
        old_phase = bus.phase
        samples = 0
        try:
            bus.phase = "infer_wait"
            # Preserve actual CMD96 samples at the normal control cadence.
            # Never interpolate, reset the baseline or write motion while waiting.
            while not wait([pending], timeout=DT).done:
                check_stop(self.stop)
                bus.read_positions()
                samples += 1
            result = pending.result()
            check_stop(self.stop)
            # Close the remaining gap before the next action. Feedback faults
            # propagate before the chunk can be used, even on a fast response.
            bus.read_positions()
            return result, samples + 1
        finally:
            bus.phase = old_phase

    def policy(self, phase, initial=None, *, network):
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
            if used:
                (chunk, ms, rtt, mon), samples = self.infer_with_feedback(network, obs)
            else:
                chunk, ms, rtt, mon = self.client.infer(q, front, wrist, s.DEFAULT_PROMPT, use_monitor=True)
                samples = 0  # The first action has a separate stationary double read.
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
                    infer_feedback_reads=samples,
                    monitor=mon,
                )
            )
            print(f"[{phase} {used:3d}]", s.format_monitor_line(idx, mon), "仅记录" if mon["alarm"] else "")
            if used == 0:
                need(np.max(np.abs(chunk[0, :5] - q[:5])) <= 350, "首步预测偏差过大，停止。")
                if phase == "pre":
                    print("2 秒后开始。全程自主，不接管。[q] 结束，[h] 需要帮助并结束。急停请用现场装置。")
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
                    return "help_requested"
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

    def execute(self, first):
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-http") as network:
                reason = self.policy("pre", first, network=network)
            self.note(reason)
            print("本局结束原因", reason)
            self.client.monitor_end_episode()
            self.settle_feedback()
            return reason
        finally:
            self.writer.close()
            for name, rows in [("trajectory", self.rows), ("monitor", self.chunks), ("events", self.events)]:
                with (self.folder / (name + ".jsonl")).open("w") as f:
                    for row in rows:
                        print(json.dumps(row), file=f)

    def stats(self):
        return dict(
            human_steps=0, human_seconds=0, had_handoff=False,
            steps_executed=len(self.rows), policy_steps=len(self.rows),
            chunks_queried=len(self.chunks),
            monitor_alarms=sum(c["monitor"]["alarm"] for c in self.chunks),
            first_alarm=next((c["step"] for c in self.chunks if c["monitor"]["alarm"]), None),
            bounds_clips=sum(r["bounds_clipped"] for r in self.rows),
            rate_clips=sum(r["rate_clipped"] for r in self.rows),
            frames_saved=self.writer.frames_saved,
            frames_dropped=self.writer.dropped,
            frame_writer_error=str(self.writer.error) if self.writer.error else None,
        )
