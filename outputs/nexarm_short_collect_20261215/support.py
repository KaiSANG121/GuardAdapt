#!/usr/bin/env python3
"""Frozen Base I/O and motion helpers derived from nexarm_feedback_20261214/paired_rollout.py."""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import queue
import select
import struct
import sys
import termios
import threading
import time
import tty
import urllib.parse

import cv2
import numpy as np

from lerobot.motors.nexarm.nexarm import JOINT_NAMES
from lerobot.robots.nexarm_follower import NexArmFollower

DEFAULT_SERVER_URL = "http://127.0.0.1:8765"
DEFAULT_PROMPT = "open the drawer, pick the yellow cube, put it in, and close the drawer"
LOCK_CAMERAS_SH = pathlib.Path("/home/kaisang/GuardAdapt/real_robot/lock_cameras.sh")

# Safe workspace limits in 0-4095 raw servo ticks (dataset min/max + margin).
SAFE_MIN = np.array([1650.0, 1150.0, 950.0, 850.0, 1700.0, 1000.0], dtype=np.float32)
SAFE_MAX = np.array([2750.0, 2150.0, 2550.0, 2450.0, 2850.0, 3000.0], dtype=np.float32)
# Canonical 50-demo starting pose (median across nexarm_drawer_50_v21 episode starts).
DEFAULT_HOME_POSE = np.array([2067.0, 1447.0, 1559.0, 1413.0, 2042.0, 1361.0], dtype=np.float32)

CORRUPT_MARGIN = 5.0


def build_home_waypoints(
    start_pos: np.ndarray,
    home_pos: np.ndarray,
    max_step: float = 25.0,
) -> list[np.ndarray]:
    """Build a 2-stage cosine trajectory: (1) lift/retract up, (2) center to Home."""
    target = np.clip(np.asarray(home_pos, dtype=np.float32), SAFE_MIN, SAFE_MAX)
    cur = np.asarray(start_pos, dtype=np.float32).copy()
    step_lim = max(1.0, float(max_step))
    if float(np.max(np.abs(target - cur))) <= 15.0:
        return []

    def _cos_interp(p0: np.ndarray, p1: np.ndarray) -> list[np.ndarray]:
        diff = float(np.max(np.abs(p1 - p0)))
        if diff <= 1e-3:
            return []
        n = max(1, int(np.ceil(1.6 * diff / step_lim)))
        wps: list[np.ndarray] = []
        p1_clamped = np.clip(p1, SAFE_MIN, SAFE_MAX)
        for k in range(1, n + 1):
            alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / n)))
            wp = p1_clamped if k == n else np.clip(p0 + alpha * (p1 - p0), SAFE_MIN, SAFE_MAX)
            wps.append(wp.astype(np.float32))
        return wps

    # Stage 1: Lift/retract shoulder_lift, elbow_flex, wrist_flex up first before panning.
    lift = cur.copy()
    for idx in (1, 2, 3):
        lift[idx] = min(float(cur[idx]), float(target[idx]))
    waypoints = _cos_interp(cur, lift) if float(np.max(np.abs(lift - cur))) > 15.0 else []
    stage1_end = waypoints[-1] if waypoints else cur

    # Stage 2: Smoothly center all 6 joints to exact Home pose.
    waypoints.extend(_cos_interp(stage1_end, target))
    return waypoints


def build_infer_payload(
    state: np.ndarray,
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    prompt: str,
    *,
    use_monitor: bool = False,
) -> bytes:
    state_arr = np.asarray(state, dtype=np.float32).reshape(6)
    front_u8 = np.ascontiguousarray(front_rgb, dtype=np.uint8)
    wrist_u8 = np.ascontiguousarray(wrist_rgb, dtype=np.uint8)
    hdr = json.dumps(
        {
            "state": state_arr.tolist(),
            "prompt": prompt,
            "front_shape": list(front_u8.shape),
            "wrist_shape": list(wrist_u8.shape),
            "use_monitor": bool(use_monitor),
        }
    ).encode("utf-8")
    return struct.pack(">I", len(hdr)) + hdr + front_u8.tobytes() + wrist_u8.tobytes()


class PolicyHTTPClient:
    expected_enabled = False

    def __init__(self, server_url: str, timeout_s: float = 15.0) -> None:
        parsed = urllib.parse.urlparse(server_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.timeout_s = timeout_s
        self.conn: http.client.HTTPConnection | None = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        return self.conn

    def health(self) -> dict:
        conn = self._ensure_conn()
        conn.request("GET", "/health")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Health check failed HTTP {resp.status}: {body.decode('utf-8', 'ignore')}")
        return json.loads(body.decode("utf-8"))

    def _post_json(self, path: str, payload_obj: dict, *, timeout_s: float | None = None) -> dict:
        if path not in ("/monitor/reset", "/monitor/end_episode"):
            raise ValueError("Monitor requests only")
        body = json.dumps(payload_obj).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
        if timeout_s is not None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=float(timeout_s))
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                resp_body = resp.read()
            finally:
                conn.close()
            if resp.status != 200:
                raise RuntimeError(f"POST {path} HTTP {resp.status}: {resp_body.decode('utf-8', 'ignore')}")
            return json.loads(resp_body.decode("utf-8"))

        for attempt in range(2):
            try:
                conn = self._ensure_conn()
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                if resp.status != 200:
                    raise RuntimeError(
                        f"POST {path} HTTP {resp.status}: {resp_body.decode('utf-8', 'ignore')}"
                    )
                return json.loads(resp_body.decode("utf-8"))
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")

    def monitor_reset(self, metric: str = "", alpha: float | None = None) -> dict:
        obj: dict = {"metric": metric, "use_aci": False}
        if alpha is not None:
            obj["alpha"] = float(alpha)
        return self._post_json("/monitor/reset", obj)

    def monitor_end_episode(self) -> dict:
        return self._post_json("/monitor/end_episode", {})

    def infer(
        self,
        state: np.ndarray,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        prompt: str,
        *,
        use_monitor: bool = False,
    ) -> tuple[np.ndarray, float, float, dict | None]:
        payload = build_infer_payload(state, front_rgb, wrist_rgb, prompt, use_monitor=use_monitor)
        t0 = time.perf_counter()
        for attempt in range(2):
            try:
                conn = self._ensure_conn()
                conn.request(
                    "POST",
                    "/infer",
                    body=payload,
                    headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(payload))},
                )
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"Infer HTTP {resp.status}: {body.decode('utf-8', 'ignore')}")
                data = json.loads(body.decode("utf-8"))
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                if (
                    data.get("adapter_enabled") is not self.expected_enabled
                    or data.get("update_count") != self.expected_count
                ):
                    raise RuntimeError("服务权重发生变化")
                actions = np.asarray(data["actions"], dtype=np.float32)
                if actions.shape != (20, 6) or not np.isfinite(actions).all():
                    raise RuntimeError("推理输出异常")
                return actions, float(data["infer_ms"]), rtt_ms, data.get("monitor")
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None


class FrameWriter:
    """Asynchronous JPEG frame writer so disk encoding never blocks the 20 Hz loop."""

    def __init__(self, frames_dir: pathlib.Path, jpeg_quality: int = 95) -> None:
        self.frames_dir = frames_dir
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        self.q: queue.Queue[tuple[int, np.ndarray, np.ndarray] | None] = queue.Queue(maxsize=256)
        self.frames_saved = 0
        self.dropped = 0
        self.error: Exception | None = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def enqueue(self, step_idx: int, front_rgb: np.ndarray, wrist_rgb: np.ndarray) -> None:
        try:
            self.q.put((step_idx, front_rgb.copy(), wrist_rgb.copy()), timeout=2.0)
        except queue.Full:
            self.dropped += 1

    def _worker(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            step_idx, front_rgb, wrist_rgb = item
            try:
                f_path = self.frames_dir / f"front_{step_idx:05d}.jpg"
                w_path = self.frames_dir / f"wrist_{step_idx:05d}.jpg"
                wrote_front = cv2.imwrite(
                    str(f_path), cv2.cvtColor(front_rgb, cv2.COLOR_RGB2BGR), self.encode_params
                )
                wrote_wrist = cv2.imwrite(
                    str(w_path), cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), self.encode_params
                )
                if not (wrote_front and wrote_wrist):
                    raise IOError("JPEG write failure")
                self.frames_saved += 1
            except Exception as exc:
                self.error = exc
            finally:
                self.q.task_done()

    def close(self) -> None:
        self.q.put(None)
        self.q.join()
        self._thread.join(timeout=10.0)


class CbreakTerminal:
    """Session-scoped cbreak terminal helper for single-key stop/handoff/judge/next prompts."""

    def __init__(self) -> None:
        self.is_tty = sys.stdin.isatty()
        self.fd = sys.stdin.fileno() if self.is_tty else None
        self.old_attrs = None

    def __enter__(self) -> "CbreakTerminal":
        if self.is_tty and self.fd is not None:
            self.old_attrs = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
        return self

    def flush(self) -> None:
        if self.is_tty and self.fd is not None:
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def poll_key(self) -> str | None:
        if not self.is_tty or self.fd is None:
            return None
        r, _, _ = select.select([self.fd], [], [], 0)
        if r:
            ch = os.read(self.fd, 1).decode("utf-8", "ignore").lower()
            if not ch:
                raise KeyboardInterrupt
            return ch
        return None

    def poll_quit(self) -> bool:
        return self.poll_key() == "q"

    def wait_key(self, valid_chars: str, stop_flag: dict[str, bool]) -> str:
        if not self.is_tty or self.fd is None:
            return valid_chars[0]
        self.flush()
        valid_set = set(valid_chars.lower())
        while not stop_flag["flag"]:
            r, _, _ = select.select([self.fd], [], [], 0.1)
            if r:
                raw = os.read(self.fd, 1)
                if not raw:
                    raise KeyboardInterrupt
                ch = raw.decode("utf-8", "ignore").lower()
                if ch in valid_set:
                    print(ch, flush=True)
                    return ch
        raise KeyboardInterrupt

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.is_tty and self.fd is not None and self.old_attrs is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_attrs)


def extract_state_and_images(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.array([float(obs[f"{name}.pos"]) for name in JOINT_NAMES], dtype=np.float32)
    front_rgb = np.asarray(obs["front"], dtype=np.uint8)
    wrist_rgb = np.asarray(obs["wrist"], dtype=np.uint8)
    return state, front_rgb, wrist_rgb


def read_valid_observation(
    robot: NexArmFollower, max_tries: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    last_state = None
    for _ in range(max_tries):
        obs = robot.get_observation()
        state, front_rgb, wrist_rgb = extract_state_and_images(obs)
        last_state = state
        if np.all((state > 50.0) & (state < 4045.0)):
            return state, front_rgb, wrist_rgb
        time.sleep(0.1)
    raise RuntimeError(
        f"Invalid servo positions after {max_tries} reads: {last_state.tolist() if last_state is not None else None}. "
        "Please check that the NexArm 12V power switch is ON and serial cable is seated."
    )


def blend_chunk_boundary(
    new_chunk: np.ndarray,
    prev_chunk: np.ndarray | None,
    prev_steps_executed: int,
    last_safe_act: np.ndarray | None,
    blend_steps: int = 3,
) -> np.ndarray:
    """Smooth chunk-to-chunk transitions using offset-anchored continuation of the previous chunk."""
    out = np.array(new_chunk, dtype=np.float32, copy=True)
    if (
        blend_steps <= 0
        or prev_chunk is None
        or last_safe_act is None
        or prev_steps_executed <= 0
        or prev_steps_executed >= prev_chunk.shape[0]
    ):
        return out
    max_j = min(int(blend_steps), out.shape[0], prev_chunk.shape[0] - prev_steps_executed)
    if max_j <= 0:
        return out
    last_safe = np.asarray(last_safe_act, dtype=np.float32)
    prev_anchor = np.asarray(prev_chunk[prev_steps_executed - 1], dtype=np.float32)
    for j in range(max_j):
        w = float(j + 1) / float(max_j + 1)
        prev_cont = last_safe + (
            np.asarray(prev_chunk[prev_steps_executed + j], dtype=np.float32) - prev_anchor
        )
        out[j] = (1.0 - w) * prev_cont + w * out[j]
    return out


def apply_safety_filter(
    raw_action: np.ndarray,
    ref_pos: np.ndarray,
    max_arm_delta: float,
    max_gripper_delta: float,
) -> tuple[np.ndarray, bool, bool]:
    if not np.isfinite(raw_action).all():
        raise RuntimeError(f"Non-finite predicted action: {raw_action}")

    bounded = np.clip(raw_action, SAFE_MIN, SAFE_MAX)
    bounds_clipped = bool(np.any(bounded != raw_action))

    max_deltas = np.array(
        [max_arm_delta, max_arm_delta, max_arm_delta, max_arm_delta, max_arm_delta, max_gripper_delta],
        dtype=np.float32,
    )
    delta = bounded - ref_pos
    clipped_delta = np.clip(delta, -max_deltas, max_deltas)
    rate_clipped = bool(np.any(clipped_delta != delta))
    safe_action = ref_pos + clipped_delta
    return safe_action, bounds_clipped, rate_clipped


def move_to_home_safely(
    robot: NexArmFollower,
    home_pos: np.ndarray,
    sigint_flag: dict[str, bool],
    *,
    max_step: float = 25.0,
    home_speed: int = 600,
    fps: float = 20.0,
    countdown_s: int = 0,
) -> np.ndarray | None:
    """Smoothly return the follower arm to the canonical Home pose in 2 stages."""
    robot.bus.phase = "home_begin"
    cur_pos = np.asarray(robot.bus.read_positions(confirm=True), dtype=np.float32)
    waypoints = build_home_waypoints(cur_pos, home_pos, max_step=max_step)
    if not waypoints:
        print("[Home] 机械臂已在 Home 姿态附近，无需移动。")
        return cur_pos

    dt = 1.0 / max(1.0, float(fps))
    dur_s = len(waypoints) * dt
    print(
        f"[Home] 正在平滑回位至任务起始 Home 姿态（2 段抬臂回中，{len(waypoints)} 步 / 约 {dur_s:.1f}s，Ctrl-C 可随时中止）...",
        flush=True,
    )
    if countdown_s > 0:
        for sec in range(int(countdown_s), 0, -1):
            if sigint_flag["flag"]:
                return cur_pos
            print(f"  {sec}...", flush=True)
            time.sleep(1.0)

    last_sent = cur_pos
    cur_int = [int(round(x)) for x in cur_pos]
    try:
        robot.bus.write_motion_params(acc=50, speed=int(home_speed))
        robot.bus.write_positions(cur_int)
        robot.bus.set_torque(True)
        for wp in waypoints:
            if sigint_flag["flag"]:
                hold_int = [int(round(x)) for x in last_sent]
                robot.bus.write_positions(hold_int)
                print("\n[Home] 收到中止信号，已立即保持当前位置。")
                return last_sent
            t0 = time.perf_counter()
            cmd = {f"{name}.pos": float(wp[idx]) for idx, name in enumerate(JOINT_NAMES)}
            robot.bus.phase = "home_path"
            robot.bus.read_positions()
            robot.send_action(cmd)
            last_sent = wp
            elapsed = time.perf_counter() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)
        time.sleep(0.25)
    finally:
        if not robot.bus.tripped:
            robot.bus.write_motion_params(acc=robot.config.motion_acc, speed=robot.config.motion_speed)
    robot.bus.phase = "home_end"
    return np.asarray(robot.bus.read_positions(confirm=True), dtype=np.float32)


def format_monitor_line(chunk_idx: int, mon: dict) -> str:
    th = mon.get("threshold")
    th_s = (
        f"{th:.2f}" if isinstance(th, float) and th % 1 != 0 else (str(int(th)) if th is not None else "inf")
    )
    pca_th = mon.get("pca_threshold")
    pca_s = (
        f"{mon.get('pca_mean', 0.0):.1f}/{pca_th:.1f}"
        if pca_th is not None
        else f"{mon.get('pca_mean', 0.0):.1f}"
    )
    return (
        f"[Mon chunk={chunk_idx:2d}] p={mon['progress']:.2f} ema={mon['ema']:.2f} "
        f"{mon['metric']}={mon['score']:.3g}/{th_s} pca={pca_s} alarm={mon['alarm']}"
    )


def compute_clutch_target(
    leader_act: np.ndarray,
    hold_pos: np.ndarray,
    arm_offset: np.ndarray,
    grip_latched: bool,
    grip_latch_tol: float = 120.0,
) -> tuple[np.ndarray, bool]:
    """Apply relative arm offset + gripper pickup latch so engagement has zero snap."""
    target = np.empty(6, dtype=np.float32)
    target[:5] = np.asarray(leader_act[:5], dtype=np.float32) + np.asarray(arm_offset, dtype=np.float32)
    if not grip_latched and abs(float(leader_act[5]) - float(hold_pos[5])) <= grip_latch_tol:
        grip_latched = True
    target[5] = float(leader_act[5]) if grip_latched else float(hold_pos[5])
    return target, grip_latched
