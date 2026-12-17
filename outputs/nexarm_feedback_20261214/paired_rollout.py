#!/usr/bin/env python3
"""Safe 20 Hz closed-loop real-robot rollout client for NexArm + GuardAdapt pi0.5 server."""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import pathlib
import queue
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.parse

import cv2
import numpy as np
from feedback import FeedbackFollower, FeedbackFault, VERSION

from lerobot.cameras.opencv.configuration_opencv import ColorMode, OpenCVCameraConfig
from lerobot.motors.nexarm.nexarm import JOINT_NAMES
from lerobot.robots.nexarm_follower import NexArmFollower, NexArmFollowerConfig

DEFAULT_SERVER_URL = "http://127.0.0.1:8765"
DEFAULT_PROMPT = "open the drawer, pick the yellow cube, put it in, and close the drawer"
LOCK_CAMERAS_SH = pathlib.Path("/home/kaisang/GuardAdapt/real_robot/lock_cameras.sh")

# Safe workspace limits in 0-4095 raw servo ticks (dataset min/max + margin).
SAFE_MIN = np.array([1650.0, 1150.0, 950.0, 850.0, 1700.0, 1000.0], dtype=np.float32)
SAFE_MAX = np.array([2750.0, 2150.0, 2550.0, 2450.0, 2850.0, 3000.0], dtype=np.float32)
# Canonical 50-demo starting pose (median across nexarm_drawer_50_v21 episode starts).
DEFAULT_HOME_POSE = np.array([2067.0, 1447.0, 1559.0, 1413.0, 2042.0, 1361.0], dtype=np.float32)

CORRUPT_MARGIN = 5.0


def parse_home_pose(spec: str) -> np.ndarray:
    """Parse a 6-joint comma-separated Home pose string and validate bounds."""
    text = str(spec or "").strip()
    if not text:
        return DEFAULT_HOME_POSE.copy()
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 6:
        raise ValueError(f"--home-pose requires 6 comma-separated numbers, got {len(parts)}: {spec!r}")
    pose = np.array([float(p) for p in parts], dtype=np.float32)
    if not np.isfinite(pose).all():
        raise ValueError(f"--home-pose contains non-finite values: {pose.tolist()}")
    if np.any(pose < SAFE_MIN) or np.any(pose > SAFE_MAX):
        raise ValueError(
            f"--home-pose {pose.tolist()} outside safe bounds "
            f"[{SAFE_MIN.tolist()}, {SAFE_MAX.tolist()}]"
        )
    return pose


def build_home_waypoints(
    start_pos: np.ndarray,
    home_pos: np.ndarray,
    max_step: float = 25.0,
) -> list[np.ndarray]:
    """Build a 2-stage collision-free cosine trajectory: (1) lift/retract up, (2) center to Home."""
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
                    raise RuntimeError(f"POST {path} HTTP {resp.status}: {resp_body.decode('utf-8', 'ignore')}")
                return json.loads(resp_body.decode("utf-8"))
            except (http.client.HTTPException, BrokenPipeError, ConnectionResetError):
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("Unreachable")

    def monitor_reset(self, metric: str = "", alpha: float | None = None) -> dict:
        obj: dict = {"metric": metric}
        if alpha is not None:
            obj["alpha"] = float(alpha)
        return self._post_json("/monitor/reset", obj)

    def monitor_end_episode(self) -> dict:
        return self._post_json("/monitor/end_episode", {})

    def set_adapter_mode(
        self,
        *,
        enabled: bool | None = None,
        reset: bool = False,
        load_path: str | None = None,
        clear_rescue_dirs: bool = False,
        merge_for_inference: bool | None = None,
    ) -> dict:
        obj: dict = {"reset": bool(reset), "clear_rescue_dirs": bool(clear_rescue_dirs)}
        if enabled is not None:
            obj["enabled"] = bool(enabled)
        if load_path is not None:
            obj["load_path"] = str(load_path)
        if merge_for_inference is not None:
            obj["merge_for_inference"] = bool(merge_for_inference)
        return self._post_json("/adapter/mode", obj)

    def adapt(
        self,
        rescue_dirs: list[str],
        *,
        accumulate: bool = True,
        steps: int = 50,
        sup_count: int = 8,
        anchor_count: int = 4,
        anchor_weight: float = 2.0,
        micro: int = 4,
        stride: int = 2,
        lr: float = 5e-5,
        trim_still: bool = True,
        save_tag: str = "",
        reset_lora: bool = False,
        timeout_s: float = 600.0,
    ) -> dict:
        obj = {
            "rescue_dirs": list(rescue_dirs),
            "accumulate": bool(accumulate),
            "steps": int(steps),
            "sup_count": int(sup_count),
            "anchor_count": int(anchor_count),
            "anchor_weight": float(anchor_weight),
            "micro": int(micro),
            "stride": int(stride),
            "lr": float(lr),
            "trim_still": bool(trim_still),
            "save_tag": save_tag,
            "reset_lora": bool(reset_lora),
        }
        return self._post_json("/adapt", obj, timeout_s=timeout_s)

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
                actions = np.asarray(data["actions"], dtype=np.float32)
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
                cv2.imwrite(str(f_path), cv2.cvtColor(front_rgb, cv2.COLOR_RGB2BGR), self.encode_params)
                cv2.imwrite(str(w_path), cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), self.encode_params)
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
            if ch:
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
                    continue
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


def read_valid_observation(robot: NexArmFollower, max_tries: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def read_leader_action(leader, prev_action: np.ndarray | None = None, max_tries: int = 5) -> np.ndarray:
    last_arr = None
    for _ in range(max_tries):
        raw_dict = leader.get_action()
        arr = np.array([float(raw_dict[f"{name}.pos"]) for name in JOINT_NAMES], dtype=np.float32)
        last_arr = arr
        corrupt = (arr <= CORRUPT_MARGIN) | (arr >= (4095.0 - CORRUPT_MARGIN)) | ~np.isfinite(arr)
        if not np.any(corrupt):
            return arr
        if prev_action is not None:
            return np.where(corrupt, prev_action, arr).astype(np.float32)
        time.sleep(0.02)
    raise RuntimeError(f"Invalid leader servo positions: {last_arr.tolist() if last_arr is not None else None}")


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
        prev_cont = last_safe + (np.asarray(prev_chunk[prev_steps_executed + j], dtype=np.float32) - prev_anchor)
        out[j] = (1.0 - w) * prev_cont + w * out[j]
    return out


def summarize_rescue_quality(log_records: list[str], human_steps_added: int, fps: float) -> str | None:
    """Print-only feedback summarizing trimmed duration, arm speed, and still percentage of a rescue segment."""
    if human_steps_added <= 1 or not log_records:
        return None
    tail = log_records[-human_steps_added:]
    acts = np.asarray(
        [json.loads(line)["safe_act"] for line in tail if json.loads(line).get("control_mode") == "human"],
        dtype=np.float32,
    )
    if len(acts) < 2:
        return None
    step_all = np.max(np.abs(np.diff(acts, axis=0)), axis=1)
    moving = np.where(step_all >= 4.0)[0]
    if len(moving) > 0:
        sh = max(0, int(moving[0]) - 2)
        st = min(len(acts), int(moving[-1]) + 6)
        seg = acts[sh:st] if st > sh else acts
    else:
        seg = acts
    if len(seg) < 2:
        return None
    eff_len = len(seg)
    eff_s = eff_len / max(1.0, float(fps))
    arm_spd = float(np.mean(np.max(np.abs(np.diff(seg[:, :5], axis=0)), axis=1)))
    seg_all = np.max(np.abs(np.diff(seg, axis=0)), axis=1)
    still_pct = float(100.0 * np.mean(seg_all < 5.0))
    return (
        f"[Rescue Quality] 有效段={eff_len}步 ({eff_s:.1f}s) | "
        f"手臂均速={arm_spd:.1f} ticks/步 | 停滞(<5)={still_pct:.1f}% (Clean参考: 13.5 ticks/步, 41%)"
    )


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


def make_episode_dir(root_dir: pathlib.Path, tag: str, ep_idx: int, num_episodes: int) -> pathlib.Path:
    root_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if num_episodes > 1:
        prefix = f"{tag}_ep{ep_idx:02d}_{ts}" if tag else f"ep{ep_idx:02d}_{ts}"
    else:
        prefix = f"{tag}_{ts}" if tag else f"ep_{ts}"
    cand = root_dir / prefix
    suffix = 1
    while cand.exists():
        cand = root_dir / f"{prefix}_{suffix}"
        suffix += 1
    cand.mkdir(parents=True, exist_ok=False)
    return cand


def disable_torque_safely(robot: NexArmFollower, last_state: np.ndarray | None) -> None:
    try:
        if last_state is not None:
            pos_int = [int(round(x)) for x in last_state]
            robot.bus.write_positions(pos_int)
            time.sleep(0.3)
        robot.bus.set_torque(False)
        time.sleep(0.05)
        robot.bus.set_torque(False)
    except Exception as exc:
        print(f"[rollout] Warning while disabling torque: {exc}")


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
    """Smoothly return the follower arm to the canonical Home pose in 2 collision-free stages."""
    robot.bus.phase = "home_begin"
    cur_pos = np.asarray(robot.bus.read_positions(confirm=True), dtype=np.float32)
    waypoints = build_home_waypoints(cur_pos, home_pos, max_step=max_step)
    if not waypoints:
        print("[Home] 机械臂已在 Home 姿态附近，无需移动。")
        return cur_pos

    dt = 1.0 / max(1.0, float(fps))
    dur_s = len(waypoints) * dt
    print(
        f"[Home] 正在平滑回位至任务起始 Home 姿态（2 段防碰撞抬臂回中，{len(waypoints)} 步 / 约 {dur_s:.1f}s，Ctrl-C 可随时中止）...",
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
    th_s = f"{th:.2f}" if isinstance(th, float) and th % 1 != 0 else (str(int(th)) if th is not None else "inf")
    pca_th = mon.get("pca_threshold")
    pca_s = f"{mon.get('pca_mean', 0.0):.1f}/{pca_th:.1f}" if pca_th is not None else f"{mon.get('pca_mean', 0.0):.1f}"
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


def run_leader_rescue(
    *,
    robot: NexArmFollower,
    leader,
    term: CbreakTerminal,
    sigint_flag: dict[str, bool],
    args: argparse.Namespace,
    hold_pos: np.ndarray,
    steps_executed: int,
    t_ep_start: float,
    ep_dir: pathlib.Path | None,
    frame_writer: FrameWriter | None,
    log_records: list[str],
    dt_target: float,
) -> tuple[str, int, int, np.ndarray, int, int]:
    """Safely align or clutch-lock leader to follower hold pose and record 20 Hz human rescue steps.

    Returns (action_result, steps_executed, human_steps_added, last_state, b_clips, r_clips),
    where action_result is one of {"done", "return_policy", "abort", "cancel"}.
    """
    b_clips = 0
    r_clips = 0
    human_steps = 0
    last_state = hold_pos.copy()

    if leader is None:
        print("[Handoff] ERROR: 未连接主臂 (--no-leader)，无法进入遥操作接管，返回策略或结束。")
        return "cancel", steps_executed, 0, last_state, 0, 0

    if args.live:
        hold_cmd = {f"{name}.pos": float(hold_pos[idx]) for idx, name in enumerate(JOINT_NAMES)}
        robot.send_action(hold_cmd)

    handoff_mode = getattr(args, "handoff_mode", "clutch")
    term.flush()
    prev_leader: np.ndarray | None = None
    last_print_t = 0.0
    aligned = False
    arm_offset = np.zeros(5, dtype=np.float32)
    grip_latched = True

    if handoff_mode == "clutch":
        print(
            "\n[零漂移接管准备] 从臂已在原位锁定保持。请将主臂摆到顺手相近位置后按 [g] 或 [空格] 开始控制（按 [q] 取消）"
        )
        while not sigint_flag["flag"]:
            leader_act = read_leader_action(leader, prev_action=prev_leader)
            prev_leader = leader_act
            arm_diff = float(np.max(np.abs(leader_act[:5] - hold_pos[:5])))
            grip_diff = abs(float(leader_act[5]) - float(hold_pos[5]))
            now = time.perf_counter()
            if now - last_print_t >= 0.2:
                warn_s = " (建议先靠近大致姿势留足行程)" if arm_diff > 600.0 else ""
                print(
                    f"\r[零漂移待命] 臂差={arm_diff:5.1f} 夹爪差={grip_diff:4.0f}{warn_s} -> 按 [g]/[空格] 锁定偏移并接管   ",
                    end="",
                    flush=True,
                )
                last_print_t = now
            k = term.poll_key()
            if k in ("g", " "):
                arm_offset = (hold_pos[:5] - leader_act[:5]).astype(np.float32)
                grip_latched = bool(grip_diff <= 150.0)
                grip_note = "已同步" if grip_latched else f"等待主臂夹爪靠近 {hold_pos[5]:.0f} 后接通"
                print(
                    f"\n[Handoff-Clutch] 零漂移接管已激活！已锁定相对偏移 max={float(np.max(np.abs(arm_offset))):.1f} ticks，"
                    f"夹爪{grip_note}。"
                )
                aligned = True
                break
            if k == "q":
                print("\n[Handoff] 已取消接管。")
                return "cancel", steps_executed, 0, last_state, 0, 0
            time.sleep(0.05)
    else:
        print(
            f"\n[Handoff] 请轻握主臂对齐从臂当前姿态（需 5 个关节最大误差 <= {args.handoff_align_tol:.0f} ticks 自动切入；"
            "也可按 [f] 强制平滑切入，按 [q] 取消）"
        )
        while not sigint_flag["flag"]:
            leader_act = read_leader_action(leader, prev_action=prev_leader)
            prev_leader = leader_act
            arm_diff = float(np.max(np.abs(leader_act[:5] - hold_pos[:5])))
            now = time.perf_counter()
            if now - last_print_t >= 0.25:
                print(
                    f"\r[Handoff-Align] max_arm_diff={arm_diff:5.1f} ticks (target <= {args.handoff_align_tol:.0f})   ",
                    end="",
                    flush=True,
                )
                last_print_t = now
            if arm_diff <= args.handoff_align_tol:
                print(f"\n[Handoff] 主臂已对齐（误差 {arm_diff:.1f} ticks），正式接管控制！")
                aligned = True
                break
            k = term.poll_key()
            if k == "f":
                print(f"\n[Handoff] 强制平滑切入（当前误差 {arm_diff:.1f} ticks，将受步进限速保护）！")
                aligned = True
                break
            if k == "q":
                print("\n[Handoff] 已取消接管。")
                return "cancel", steps_executed, 0, last_state, 0, 0
            time.sleep(0.05)

    if not aligned or sigint_flag["flag"]:
        return "abort", steps_executed, 0, last_state, 0, 0

    print("[Rescue] 20 Hz 人工救援录制中：按 [d]=完成任务结束本局 | [r]=交还策略继续接力 | [q]=中止本局")
    term.flush()
    ref_pos = hold_pos.copy()
    result = "done"

    while human_steps < args.max_rescue_steps and not sigint_flag["flag"]:
        k = term.poll_key()
        if k == "d":
            print(f"\n[Rescue] 人工确认救援完成（共录制 {human_steps} 步人类动作）。")
            result = "done"
            break
        if k == "r":
            print(f"\n[Rescue] 已将控制权交还策略继续运行（已录制 {human_steps} 步人类动作）。")
            result = "return_policy"
            break
        if k == "q":
            print("\n[Rescue] 手动中止。")
            result = "abort"
            break

        t_loop0 = time.perf_counter()
        live_state, step_front, step_wrist = read_valid_observation(robot)
        last_state = live_state
        leader_act = read_leader_action(leader, prev_action=prev_leader)
        prev_leader = leader_act
        if handoff_mode == "clutch":
            raw_target, grip_latched = compute_clutch_target(
                leader_act, hold_pos=hold_pos, arm_offset=arm_offset, grip_latched=grip_latched
            )
        else:
            raw_target = leader_act
        safe_act, b_clip, r_clip = apply_safety_filter(
            raw_target,
            ref_pos=ref_pos,
            max_arm_delta=args.max_arm_delta,
            max_gripper_delta=args.max_gripper_delta,
        )
        if b_clip:
            b_clips += 1
        if r_clip:
            r_clips += 1

        if args.live:
            cmd = {f"{name}.pos": float(safe_act[idx]) for idx, name in enumerate(JOINT_NAMES)}
            robot.send_action(cmd)

        if frame_writer is not None:
            frame_writer.enqueue(steps_executed, step_front, step_wrist)

        rec: dict = {
            "step": steps_executed,
            "control_mode": "human",
            "handoff_mode": handoff_mode,
            "live": bool(args.live),
            "t_rel_s": round(time.perf_counter() - t_ep_start, 4),
            "state": np.round(live_state, 2).tolist(),
            "raw_leader": np.round(leader_act, 2).tolist(),
            "clutch_target": np.round(raw_target, 2).tolist(),
            "safe_act": np.round(safe_act, 2).tolist(),
            "bounds_clipped": b_clip,
            "rate_clipped": r_clip,
        }
        if ep_dir is not None:
            rec["front_frame"] = f"frames/front_{steps_executed:05d}.jpg"
            rec["wrist_frame"] = f"frames/wrist_{steps_executed:05d}.jpg"
        log_records.append(json.dumps(rec))

        ref_pos = safe_act
        steps_executed += 1
        human_steps += 1

        if human_steps % 20 == 1:
            print(
                f"[Rescue step {human_steps:3d} / total {steps_executed:3d}] "
                f"state={np.round(live_state, 1).tolist()} -> safe={np.round(safe_act, 1).tolist()}"
            )

        elapsed = time.perf_counter() - t_loop0
        if elapsed < dt_target:
            time.sleep(dt_target - elapsed)

    return result, steps_executed, human_steps, last_state, b_clips, r_clips


def main(pair) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable torque and send actions to NexArm (default: dry-run)")
    parser.add_argument("--num-episodes", type=int, default=1, help="Number of episodes to run in this session")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--execute-steps", type=int, default=10)
    parser.add_argument(
        "--chunk-blend-steps",
        type=int,
        default=3,
        help="Blend first N steps of each new chunk with previous chunk continuation (0 = disable)",
    )
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--max-chunks", type=int, default=0, help="Optional cap on number of chunks (0 = unlimited)")
    parser.add_argument("--max-arm-delta", type=float, default=120.0)
    parser.add_argument("--max-gripper-delta", type=float, default=350.0)
    parser.add_argument("--max-initial-jump", type=float, default=350.0)
    parser.add_argument("--allow-large-start", action="store_true")
    parser.add_argument("--motion-speed", type=int, default=1500)
    parser.add_argument("--keep-torque-on-exit", action="store_true")
    parser.add_argument("--no-auto-home", action="store_true", help="Disable automatic 2-stage return to Home pose between episodes")
    parser.add_argument(
        "--home-pose",
        default="",
        help="Optional 6-joint comma-separated Home pose in raw ticks (default: 50-demo start median 2067,1447,1559,1413,2042,1361)",
    )
    parser.add_argument("--home-max-step", type=float, default=25.0, help="Max ticks per 20 Hz step during smooth return-to-home")
    parser.add_argument("--home-speed", type=int, default=600, help="Servo speed limit during smooth return-to-home")
    parser.add_argument("--skip-camera-lock", action="store_true")
    parser.add_argument("--log-jsonl", type=pathlib.Path, default=pathlib.Path("/home/kaisang/GuardAdapt/outputs/rollout_last.jsonl"))
    parser.add_argument("--save-episode-dir", type=pathlib.Path, default=None)
    parser.add_argument("--episode-tag", default="")
    parser.add_argument("--outcome", choices=("", "success", "fail", "abort", "unknown"), default="")
    parser.add_argument("--jpeg-quality", type=int, default=95)

    # GuardAdapt flags
    parser.add_argument("--guardadapt", action="store_true", help="Enable live bypass monitor, leader handoff, and online update shortcuts")
    parser.add_argument("--monitor-metric", default="", help="Override server monitor metric (default: max_stall)")
    parser.add_argument("--monitor-alpha", type=float, default=0.05, help="Conformal significance level alpha")
    parser.add_argument("--monitor-only", action="store_true", help="Log alarms without pausing for leader handoff")
    parser.add_argument("--leader-port", default="/dev/nexarm_leader")
    parser.add_argument("--no-leader", action="store_true", help="Disable connecting leader teleoperator even under --guardadapt")
    parser.add_argument("--handoff-mode", choices=("clutch", "absolute"), default="clutch", help="Handoff alignment mode (default: clutch = zero-drift relative offset)")
    parser.add_argument("--handoff-align-tol", type=float, default=180.0)
    parser.add_argument("--max-rescue-steps", type=int, default=600)
    parser.add_argument("--adapt-steps", type=int, default=50)
    parser.add_argument("--adapt-sup-count", type=int, default=8)
    parser.add_argument("--adapt-anchor-count", type=int, default=4)
    parser.add_argument("--adapt-anchor-weight", type=float, default=2.0)
    parser.add_argument("--adapt-micro", type=int, default=4)
    parser.add_argument("--adapt-stride", type=int, default=2)
    parser.add_argument("--adapt-lr", type=float, default=5e-5)
    parser.add_argument(
        "--seed-rescue-dirs",
        nargs="*",
        default=[],
        help="Existing successful rescue episode dirs to pre-populate the rescue pool",
    )
    parser.add_argument(
        "--adapt-reset-lora",
        action="store_true",
        help="Reset LoRA weights to fresh initialization before training on the rescue pool",
    )
    parser.add_argument(
        "--adapt-no-accumulate",
        action="store_true",
        help="Replace server rescue_dirs with current session pool instead of accumulating onto old server dirs",
    )
    parser.add_argument("--adapter-mode", choices=("auto", "enabled", "disabled"), default="auto")
    args = parser.parse_args()

    num_episodes = max(1, int(args.num_episodes))
    execute_steps = max(1, min(20, int(args.execute_steps)))
    dt_target = 1.0 / float(args.fps)
    mode_label = "LIVE" if args.live else "DRY-RUN"
    home_pose = parse_home_pose(args.home_pose)
    auto_home = bool(args.live and not args.no_auto_home)

    sigint_flag = {"flag": False}

    def _sig_handler(signum, frame) -> None:
        sigint_flag["flag"] = True

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    if not args.skip_camera_lock and LOCK_CAMERAS_SH.is_file():
        print(f"[rollout] Locking cameras via {LOCK_CAMERAS_SH} ...")
        subprocess.run(["bash", str(LOCK_CAMERAS_SH)], check=True)

    client = PolicyHTTPClient(args.server_url)
    health = client.health()
    print(f"[rollout] Policy server OK: {health}")

    if args.guardadapt and not health.get("guardadapt_enabled", False):
        print("[rollout] WARNING: server guardadapt_enabled=False; monitor/adapt may fail if cal_dir is missing.")

    if args.adapter_mode == "enabled":
        res_m = client.set_adapter_mode(enabled=True)
        print(f"[rollout] Adapter mode forced ON: {res_m}")
    elif args.adapter_mode == "disabled":
        res_m = client.set_adapter_mode(enabled=False)
        print(f"[rollout] Adapter mode forced OFF (Base): {res_m}")

    leader = None
    if args.guardadapt and not args.no_leader:
        from lerobot.teleoperators.nexarm_leader import NexArmLeader, NexArmLeaderConfig

        leader = NexArmLeader(NexArmLeaderConfig(port=args.leader_port, baudrate=1_000_000))

    robot_cfg = NexArmFollowerConfig(
        port="/dev/nexarm_follower",
        baudrate=1_000_000,
        id="nexarm_follower",
        disable_torque_on_disconnect=not args.keep_torque_on_exit,
        motion_acc=100,
        motion_speed=args.motion_speed,
        cameras={
            "front": OpenCVCameraConfig(
                index_or_path=pathlib.Path("/dev/cam_third"),
                width=640,
                height=480,
                fps=30,
                fourcc="MJPG",
                color_mode=ColorMode.RGB,
            ),
            "wrist": OpenCVCameraConfig(
                index_or_path=pathlib.Path("/dev/cam_wrist"),
                width=640,
                height=480,
                fps=30,
                fourcc="YUYV",
                color_mode=ColorMode.RGB,
            ),
        },
    )
    if not (args.live and auto_home and args.save_episode_dir and not args.guardadapt):
        raise RuntimeError("此入口仅用于冻结 Base 和自动回位的 OOD 排程")
    robot = FeedbackFollower(robot_cfg,args.save_episode_dir,SAFE_MIN,SAFE_MAX)
    args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_dir = pathlib.Path("/home/kaisang/GuardAdapt/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    session_results: list[dict] = []
    session_rescue_dirs: list[str] = []
    seen_seed_dirs: set[str] = set()
    for raw_seed in args.seed_rescue_dirs:
        seed_path = pathlib.Path(raw_seed).expanduser().resolve()
        if not (seed_path / "meta.json").is_file() or not (seed_path / "trajectory.jsonl").is_file():
            raise FileNotFoundError(f"Invalid --seed-rescue-dirs entry (missing meta.json or trajectory.jsonl): {seed_path}")
        seed_str = str(seed_path)
        if seed_str not in seen_seed_dirs:
            seen_seed_dirs.add(seed_str)
            session_rescue_dirs.append(seed_str)
    if session_rescue_dirs:
        print(f"[GuardAdapt] Pre-seeded rescue pool with {len(session_rescue_dirs)} trajectory dir(s).")
    session_abort = False

    print(
        f"[rollout] Session start: mode={mode_label}, guardadapt={args.guardadapt}, episodes={num_episodes}, "
        f"fps={args.fps}, execute_steps={execute_steps}, chunk_blend_steps={args.chunk_blend_steps}, "
        f"max_steps={args.max_steps}"
    )

    try:
        robot.connect(calibrate=False)
        if auto_home:
            init_cur, _, _ = read_valid_observation(robot)
            init_home_diff = float(np.max(np.abs(init_cur - home_pose)))
            if init_home_diff > 80.0:
                print(
                    f"[rollout] 启动检测到机械臂距 Home 姿态偏差 {init_home_diff:.1f} ticks，准备平滑回位..."
                )
                move_to_home_safely(
                    robot,
                    home_pose,
                    sigint_flag,
                    max_step=args.home_max_step,
                    home_speed=args.home_speed,
                    fps=args.fps,
                    countdown_s=2,
                )
            else:
                print("[rollout] Follower connected; arm already near Home pose (torque held).")
        else:
            robot.bus.set_torque(False)
            print("[rollout] Follower connected; torque initially OFF until episode starts.")
        if leader is not None:
            leader.connect(calibrate=False)
            print(f"[rollout] Leader connected on {args.leader_port} (torque OFF).")

        with CbreakTerminal() as term:
            for ep_idx in range(1, num_episodes + 1):
                if sigint_flag["flag"] or session_abort:
                    break

                if ep_idx == 1:
                    pair.prompt(ep_idx)
                    print("首局准备好、场内无人后按 [n] 开始，按 [x] 结束", flush=True)
                    if not term.is_tty or term.wait_key("nx", sigint_flag) != "n":
                        break
                if sigint_flag["flag"]:
                    break
                robot.bus.phase = "initial_state"
                robot.bus.trial = pair.order[ep_idx-1]["trial"]
                robot.bus.step = None
                recovery_start = robot.bus.recoveries
                health = pair.select(client, ep_idx)
                if sigint_flag["flag"]:
                    break
                print(
                    f"\n==================== Episode {ep_idx}/{num_episodes} ({mode_label} | "
                    f"adapter_enabled={health.get('adapter_enabled')} | updates={health.get('update_count', 0)}) ===================="
                )

                if args.guardadapt:
                    m_info = client.monitor_reset(metric=args.monitor_metric, alpha=args.monitor_alpha)
                    print(
                        f"[Monitor] Reset -> metric={m_info['metric']}, alpha={m_info['alpha']}, "
                        f"threshold={m_info['threshold']}, pca_threshold={m_info['pca_threshold']}"
                    )

                # Automatic Home keeps torque enabled throughout this client session.
                while True:
                    if args.guardadapt:
                        client.monitor_reset(metric=args.monitor_metric, alpha=args.monitor_alpha)
                    init_state, init_front, init_wrist = read_valid_observation(robot)
                    cv2.imwrite(str(out_dir / "rollout_front_latest.jpg"), cv2.cvtColor(init_front, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(out_dir / "rollout_wrist_latest.jpg"), cv2.cvtColor(init_wrist, cv2.COLOR_RGB2BGR))
                    print(f"[Ep {ep_idx}/{num_episodes}] Initial state: {np.round(init_state, 1).tolist()}")

                    # Pilot-only check of the original initial frame before requesting any policy action.
                    if not pair.check_start(ep_idx, init_state, cv2.cvtColor(init_front, cv2.COLOR_RGB2BGR)):
                        print("本局尚未执行。按现场规程核对摆位，清场后 [n] 复查，或 [x] 退出。",flush=True)
                        if term.wait_key("nx", sigint_flag) != "n" or sigint_flag["flag"]:
                            session_abort = True
                            break
                        health = pair.select(client, ep_idx)
                        continue
                    first_chunk, first_infer_ms, first_rtt_ms, first_mon = client.infer(
                        init_state, init_front, init_wrist, args.prompt, use_monitor=bool(args.guardadapt)
                    )
                    init_arm_jump = float(np.max(np.abs(first_chunk[0, :5] - init_state[:5])))
                    print(
                        f"[Ep {ep_idx}/{num_episodes}] Initial pred[0]: {np.round(first_chunk[0], 1).tolist()} "
                        f"(max_arm_jump={init_arm_jump:.1f} ticks, infer={first_infer_ms:.1f}ms, rtt={first_rtt_ms:.1f}ms)"
                    )
                    if first_mon is not None:
                        print("  " + format_monitor_line(0, first_mon))

                    if args.live and not args.allow_large_start and init_arm_jump > args.max_initial_jump:
                        msg = (
                            f"Initial arm jump {init_arm_jump:.1f} > --max-initial-jump {args.max_initial_jump:.1f}."
                        )
                        if num_episodes > 1 and term.is_tty:
                            print(f"[Ep {ep_idx}/{num_episodes}] WARNING: {msg}")
                            print("请微调机械臂起始姿态/场景，按 [n] 重新检测起手动作，或按 [x] 结束本轮: ", end="", flush=True)
                            k = term.wait_key("nx", sigint_flag)
                            if k == "x":
                                session_abort = True
                                break
                            continue
                        raise RuntimeError(f"Aborting live run: {msg} Pass --allow-large-start to override.")
                    break

                if session_abort or sigint_flag["flag"]:
                    break

                ep_dir: pathlib.Path | None = None
                frame_writer: FrameWriter | None = None
                if args.save_episode_dir is not None:
                    ep_dir = make_episode_dir(args.save_episode_dir, args.episode_tag, ep_idx, num_episodes)
                    frame_writer = FrameWriter(ep_dir / "frames", jpeg_quality=args.jpeg_quality)
                    print(f"[Ep {ep_idx}/{num_episodes}] Recording -> {ep_dir}")

                log_records: list[str] = []
                infer_ms_list: list[float] = [first_infer_ms]
                rtt_ms_list: list[float] = [first_rtt_ms]
                bounds_clip_count = 0
                rate_clip_count = 0
                steps_executed = 0
                human_steps_total = 0
                policy_steps_total = 0
                chunks_queried = 1
                monitor_alarms = 1 if (first_mon and first_mon.get("alarm")) else 0
                had_handoff = False
                alarm_ignored_this_ep = False
                last_mon: dict | None = first_mon
                last_state_for_release: np.ndarray = init_state.copy()

                try:
                    if args.live:
                        countdown = (2, 1) if ep_idx == 1 else (1,)
                        hint = "运行中按 [h] 主臂接管 / [q] 提前结束" if args.guardadapt else "运行中按 [q] 提前结束"
                        print(f"[Ep {ep_idx}/{num_episodes}] 即将执行（{hint}，Ctrl-C 请求退出）...")
                        for sec in countdown:
                            if sigint_flag["flag"]:
                                raise KeyboardInterrupt
                            print(f"  {sec}...", flush=True)
                            time.sleep(1.0)
                        robot.bus.before_first_action(init_state)
                        if sigint_flag["flag"]:
                            raise KeyboardInterrupt

                    t_ep_start = time.perf_counter()
                    pending_chunk: np.ndarray | None = first_chunk
                    pending_mon: dict | None = first_mon
                    prev_chunk: np.ndarray | None = None
                    prev_chunk_steps_executed = 0
                    last_policy_safe_act: np.ndarray | None = None
                    last_inf_ms = first_infer_ms
                    last_rtt_ms = first_rtt_ms
                    term.flush()

                    while steps_executed < args.max_steps and not sigint_flag["flag"]:
                        robot.bus.step = steps_executed
                        if pending_chunk is None:
                            if args.max_chunks and chunks_queried >= args.max_chunks:
                                break
                            state_now, front_rgb, wrist_rgb = read_valid_observation(robot)
                            last_state_for_release = state_now
                            chunk, last_inf_ms, last_rtt_ms, mon = client.infer(
                                state_now,
                                front_rgb,
                                wrist_rgb,
                                args.prompt,
                                use_monitor=bool(args.guardadapt),
                            )
                            chunks_queried += 1
                            infer_ms_list.append(last_inf_ms)
                            rtt_ms_list.append(last_rtt_ms)
                            last_mon = mon
                            if mon is not None:
                                print(format_monitor_line(chunks_queried - 1, mon))
                                if mon.get("alarm"):
                                    monitor_alarms += 1
                            ref_pos = state_now.copy()
                            chunk_first_obs = (state_now, front_rgb, wrist_rgb)
                        else:
                            chunk = pending_chunk
                            mon = pending_mon
                            pending_chunk = None
                            pending_mon = None
                            ref_pos = last_state_for_release.copy()
                            chunk_first_obs = (init_state, init_front, init_wrist)

                        # Handle monitor alarm before executing chunk (if enabled & not ignored)
                        trigger_handoff_reason = ""
                        if args.guardadapt and mon is not None and mon.get("alarm") and not args.monitor_only and not alarm_ignored_this_ep:
                            print("\a", end="", flush=True)
                            if args.live:
                                cmd = {f"{name}.pos": float(last_state_for_release[idx]) for idx, name in enumerate(JOINT_NAMES)}
                                robot.send_action(cmd)
                            print(
                                f"\n[ALARM] 监控器报警！{mon['metric']}={mon['score']} > {mon['threshold']} "
                                f"(pca={mon.get('pca_mean', 0.0):.1f}/{mon.get('pca_threshold')})。"
                            )
                            if leader is not None and term.is_tty:
                                print("按 [h]=主臂接管救援 | [c]=忽略本次报警继续 | [q]=结束本局 -> ", end="", flush=True)
                                k_al = term.wait_key("hcq", sigint_flag)
                                if k_al == "h":
                                    trigger_handoff_reason = "monitor_alarm"
                                elif k_al == "c":
                                    alarm_ignored_this_ep = True
                                else:
                                    break
                            elif not term.is_tty:
                                break

                        if trigger_handoff_reason:
                            had_handoff = True
                            prev_chunk = None
                            prev_chunk_steps_executed = 0
                            last_policy_safe_act = None
                            h_res, steps_executed, h_added, last_state_for_release, bc, rc = run_leader_rescue(
                                robot=robot,
                                leader=leader,
                                term=term,
                                sigint_flag=sigint_flag,
                                args=args,
                                hold_pos=last_state_for_release,
                                steps_executed=steps_executed,
                                t_ep_start=t_ep_start,
                                ep_dir=ep_dir,
                                frame_writer=frame_writer,
                                log_records=log_records,
                                dt_target=dt_target,
                            )
                            human_steps_total += h_added
                            bounds_clip_count += bc
                            rate_clip_count += rc
                            if h_added >= 20:
                                q_msg = summarize_rescue_quality(log_records, h_added, args.fps)
                                if q_msg:
                                    print(q_msg)
                            if h_res == "return_policy":
                                client.monitor_reset(metric=args.monitor_metric, alpha=args.monitor_alpha)
                                alarm_ignored_this_ep = False
                                pending_chunk = None
                                continue
                            if h_res in ("done", "abort"):
                                break

                        steps_this_chunk = min(execute_steps, chunk.shape[0], args.max_steps - steps_executed)
                        exec_chunk = blend_chunk_boundary(
                            chunk,
                            prev_chunk,
                            prev_chunk_steps_executed,
                            last_policy_safe_act,
                            blend_steps=args.chunk_blend_steps,
                        )
                        chunk_steps_done = 0
                        manual_handoff = False
                        manual_quit = False
                        for j in range(steps_this_chunk):
                            k = term.poll_key()
                            if k == "q":
                                manual_quit = True
                                break
                            if k == "h" and args.guardadapt:
                                manual_handoff = True
                                break
                            if sigint_flag["flag"]:
                                break

                            t_loop0 = time.perf_counter()
                            robot.bus.step = steps_executed
                            if j == 0:
                                live_state, step_front, step_wrist = chunk_first_obs
                            else:
                                live_state, step_front, step_wrist = read_valid_observation(robot)

                            last_state_for_release = live_state
                            raw_act = chunk[j]
                            target_act = exec_chunk[j]
                            safe_act, b_clip, r_clip = apply_safety_filter(
                                target_act,
                                ref_pos=ref_pos,
                                max_arm_delta=args.max_arm_delta,
                                max_gripper_delta=args.max_gripper_delta,
                            )
                            if b_clip:
                                bounds_clip_count += 1
                            if r_clip:
                                rate_clip_count += 1

                            if args.live:
                                if sigint_flag["flag"]:
                                    raise KeyboardInterrupt
                                cmd = {f"{name}.pos": float(safe_act[idx]) for idx, name in enumerate(JOINT_NAMES)}
                                robot.send_action(cmd)

                            if frame_writer is not None:
                                frame_writer.enqueue(steps_executed, step_front, step_wrist)

                            rec: dict = {
                                "step": steps_executed,
                                "control_mode": "policy",
                                "chunk_idx": chunks_queried - 1,
                                "chunk_step": j,
                                "live": bool(args.live),
                                "t_rel_s": round(time.perf_counter() - t_ep_start, 4),
                                "state": np.round(live_state, 2).tolist(),
                                "raw_pred": np.round(raw_act, 2).tolist(),
                                "safe_act": np.round(safe_act, 2).tolist(),
                                "bounds_clipped": b_clip,
                                "rate_clipped": r_clip,
                            }
                            if not np.allclose(target_act, raw_act, atol=1e-4):
                                rec["blended_pred"] = np.round(target_act, 2).tolist()
                            if ep_dir is not None:
                                rec["front_frame"] = f"frames/front_{steps_executed:05d}.jpg"
                                rec["wrist_frame"] = f"frames/wrist_{steps_executed:05d}.jpg"
                                if j == 0:
                                    rec["pred_chunk"] = np.round(chunk, 2).tolist()
                                    rec["infer_ms"] = last_inf_ms
                                    rec["rtt_ms"] = last_rtt_ms
                                    if mon is not None:
                                        rec["monitor"] = mon

                            log_records.append(json.dumps(rec))
                            ref_pos = safe_act
                            last_policy_safe_act = safe_act.copy()
                            chunk_steps_done += 1
                            steps_executed += 1
                            policy_steps_total += 1

                            if steps_executed % 20 == 1 or (not args.live and j == 0):
                                print(
                                    f"[step {steps_executed:3d}] state={np.round(live_state, 1).tolist()} -> "
                                    f"safe={np.round(safe_act, 1).tolist()} (b_clip={b_clip}, r_clip={r_clip})"
                                )

                            elapsed = time.perf_counter() - t_loop0
                            if elapsed < dt_target:
                                time.sleep(dt_target - elapsed)

                        if manual_quit or sigint_flag["flag"]:
                            break

                        if manual_handoff:
                            print("\a", end="", flush=True)
                            had_handoff = True
                            prev_chunk = None
                            prev_chunk_steps_executed = 0
                            last_policy_safe_act = None
                            h_res, steps_executed, h_added, last_state_for_release, bc, rc = run_leader_rescue(
                                robot=robot,
                                leader=leader,
                                term=term,
                                sigint_flag=sigint_flag,
                                args=args,
                                hold_pos=last_state_for_release,
                                steps_executed=steps_executed,
                                t_ep_start=t_ep_start,
                                ep_dir=ep_dir,
                                frame_writer=frame_writer,
                                log_records=log_records,
                                dt_target=dt_target,
                            )
                            human_steps_total += h_added
                            bounds_clip_count += bc
                            rate_clip_count += rc
                            if h_added >= 20:
                                q_msg = summarize_rescue_quality(log_records, h_added, args.fps)
                                if q_msg:
                                    print(q_msg)
                            if h_res == "return_policy":
                                client.monitor_reset(metric=args.monitor_metric, alpha=args.monitor_alpha)
                                alarm_ignored_this_ep = False
                                pending_chunk = None
                                continue
                            if h_res in ("done", "abort"):
                                break

                        prev_chunk = chunk
                        prev_chunk_steps_executed = chunk_steps_done

                        if args.max_chunks and chunks_queried >= args.max_chunks:
                            break
                except KeyboardInterrupt:
                    sigint_flag["flag"] = True
                    print(f"\n[Ep {ep_idx}/{num_episodes}] Interrupted by Ctrl-C.")
                finally:
                    if frame_writer is not None:
                        frame_writer.close()
                    if log_records:
                        payload_txt = "\n".join(log_records) + "\n"
                        args.log_jsonl.write_text(payload_txt, encoding="utf-8")
                        if ep_dir is not None:
                            (ep_dir / "trajectory.jsonl").write_text(payload_txt, encoding="utf-8")
                    if args.guardadapt:
                        try:
                            client.monitor_end_episode()
                        except Exception as exc:
                            print(f"[Monitor] Warning on end_episode: {exc}")
                    if robot.bus.tripped:
                        print("[反馈异常] 未执行自动回位，保留本次未完成记录。")
                    elif auto_home and not sigint_flag["flag"]:
                        move_to_home_safely(
                            robot,
                            home_pose,
                            sigint_flag,
                            max_step=args.home_max_step,
                            home_speed=args.home_speed,
                            fps=args.fps,
                        )
                        print(f"[Ep {ep_idx}/{num_episodes}] 机械臂已自动回 Home 悬停，请直接复位抽屉和方块即可（无需手动掰臂）。")
                    elif args.live and not args.keep_torque_on_exit:
                        disable_torque_safely(robot, last_state_for_release)
                        print(f"[Ep {ep_idx}/{num_episodes}] 机械臂扭矩已释放，可手动复位。")

                if sigint_flag["flag"]:
                    session_abort = True

                # Outcome labeling
                if args.outcome:
                    outcome = args.outcome
                elif term.is_tty and (args.live or args.save_episode_dir is not None):
                    if sigint_flag["flag"]:
                        outcome = "abort"
                    else:
                        print(
                            f"[Ep {ep_idx}/{num_episodes}] 本局结束（策略 {policy_steps_total} 步 + 人类救援 {human_steps_total} 步）。请判定结果: "
                            "按 [s]=成功  [f]=失败  [a]=中止/无效 -> ",
                            end="",
                            flush=True,
                        )
                        k = term.wait_key("sfa", sigint_flag)
                        outcome = {"s": "success", "f": "fail", "a": "abort"}[k]
                else:
                    outcome = "unknown"

                added_rescue = False
                if args.guardadapt and ep_dir is not None and human_steps_total >= 20 and outcome == "success":
                    session_rescue_dirs.append(str(ep_dir))
                    added_rescue = True
                    print(f"[GuardAdapt] 已将本局人类救援轨迹加入待微调池（共 {len(session_rescue_dirs)} 条）。")

                mean_inf = float(np.mean(infer_ms_list)) if infer_ms_list else 0.0
                mean_rtt = float(np.mean(rtt_ms_list)) if rtt_ms_list else 0.0
                health_after = client.health()
                ep_meta = {
                    "feedback_version": VERSION,
                    "feedback_recoveries": robot.bus.recoveries-recovery_start,
                    "episode_index": ep_idx,
                    **pair.metadata(ep_idx, health_after),
                    "num_episodes": num_episodes,
                    "mode": mode_label,
                    "guardadapt": bool(args.guardadapt),
                    "episode_tag": args.episode_tag,
                    "prompt": args.prompt,
                    "outcome": outcome,
                    "checkpoint": health_after.get("checkpoint"),
                    "adapter_enabled": health_after.get("adapter_enabled"),
                    "update_count": health_after.get("update_count"),
                    "fps": args.fps,
                    "execute_steps": execute_steps,
                    "chunk_blend_steps": int(args.chunk_blend_steps),
                    "steps_executed": steps_executed,
                    "policy_steps": policy_steps_total,
                    "human_steps": human_steps_total,
                    "had_handoff": had_handoff,
                    "added_to_rescue_pool": added_rescue,
                    "monitor_alarms": monitor_alarms,
                    "monitor_last": last_mon,
                    "chunks_queried": chunks_queried,
                    "mean_infer_ms": round(mean_inf, 2),
                    "mean_rtt_ms": round(mean_rtt, 2),
                    "bounds_clips": bounds_clip_count,
                    "rate_clips": rate_clip_count,
                    "frames_saved": frame_writer.frames_saved if frame_writer else 0,
                    "frames_dropped": frame_writer.dropped if frame_writer else 0,
                    "frame_writer_error": str(frame_writer.error) if (frame_writer and frame_writer.error) else None,
                    "episode_dir": str(ep_dir) if ep_dir else None,
                    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                if ep_dir is not None:
                    (ep_dir / "meta.json").write_text(json.dumps(ep_meta, indent=2) + "\n", encoding="utf-8")
                session_results.append(ep_meta)
                pair.record(ep_meta)

                s_cnt = sum(1 for r in session_results if r["outcome"] == "success")
                f_cnt = sum(1 for r in session_results if r["outcome"] == "fail")
                a_cnt = sum(1 for r in session_results if r["outcome"] == "abort")
                denom = s_cnt + f_cnt
                sr_str = f"{s_cnt}/{denom} ({100.0 * s_cnt / denom:.1f}%)" if denom > 0 else "N/A"
                print(
                    f"[Scoreboard] 已完成 {len(session_results)}/{num_episodes} 局 | "
                    f"success={s_cnt}, fail={f_cnt}, abort={a_cnt} | 有效 SR = {sr_str}"
                )

                if not session_abort and term.is_tty and (ep_idx < num_episodes or (args.guardadapt and session_rescue_dirs)):
                    while True:
                        if args.guardadapt:
                            u_hint = f" | [u]=立即在线微调(当前 {len(session_rescue_dirs)} 条救援)" if session_rescue_dirs else ""
                            n_hint = f"[n]=开始第 {ep_idx + 1}/{num_episodes} 局" if ep_idx < num_episodes else "[n]=结束本轮并查看汇总"
                            m_hint = " | [m]=重新回Home" if auto_home else ""
                            reset_target = "抽屉和方块" if auto_home else "抽屉、方块和机械臂"
                            print(
                                f"请手动复位{reset_target}，选择：{n_hint}{u_hint}{m_hint} | [b]=切换 Base/Adapted 模式 | [x]=结束 -> ",
                                end="",
                                flush=True,
                            )
                            valid_k = "nbx" + ("u" if session_rescue_dirs else "") + ("m" if auto_home else "")
                            k = term.wait_key(valid_k, sigint_flag)
                            if k == "m":
                                move_to_home_safely(
                                    robot,
                                    home_pose,
                                    sigint_flag,
                                    max_step=args.home_max_step,
                                    home_speed=args.home_speed,
                                    fps=args.fps,
                                )
                                continue
                            if k == "u":
                                eta_s = int(round(args.adapt_steps * 2.2))
                                print(
                                    f"[GuardAdapt] 开始 Arm C + VelAnc 在线更新（{args.adapt_steps} 步，"
                                    f"lr={args.adapt_lr:.1e}，batch={args.adapt_sup_count}+{args.adapt_anchor_count}，"
                                    f"anc_w={args.adapt_anchor_weight}，"
                                    f"{len(session_rescue_dirs)} 条救援轨迹，约 {eta_s} 秒）..."
                                )
                                adapt_res = client.adapt(
                                    session_rescue_dirs,
                                    accumulate=not args.adapt_no_accumulate,
                                    steps=args.adapt_steps,
                                    sup_count=args.adapt_sup_count,
                                    anchor_count=args.adapt_anchor_count,
                                    anchor_weight=args.adapt_anchor_weight,
                                    micro=args.adapt_micro,
                                    stride=args.adapt_stride,
                                    lr=args.adapt_lr,
                                    reset_lora=args.adapt_reset_lora,
                                    save_tag=f"{args.episode_tag or 'session'}_ep{ep_idx:02d}",
                                )
                                print(f"[GuardAdapt] 在线微调完成: {json.dumps(adapt_res)}")
                                continue
                            if k == "b":
                                cur_en = bool(client.health().get("adapter_enabled", True))
                                sw = client.set_adapter_mode(enabled=not cur_en)
                                print(f"[GuardAdapt] 已切换 adapter_enabled -> {sw['adapter_enabled']}")
                                continue
                            if k == "x":
                                session_abort = True
                            break
                        elif ep_idx < num_episodes:
                            pair.prompt(ep_idx + 1)
                            reset_target = "抽屉和方块" if auto_home else "抽屉、方块和机械臂"
                            m_hint = " [m]=重新回Home /" if auto_home else ""
                            print(
                                f"请手动复位{reset_target}，准备好后按 [n] 直接开始第 {ep_idx + 1}/{num_episodes} 局"
                                f"（按{m_hint} [x] 提前结束本轮）-> ",
                                end="",
                                flush=True,
                            )
                            valid_k = "nx" + ("m" if auto_home else "")
                            k = term.wait_key(valid_k, sigint_flag)
                            if k == "m":
                                move_to_home_safely(
                                    robot,
                                    home_pose,
                                    sigint_flag,
                                    max_step=args.home_max_step,
                                    home_speed=args.home_speed,
                                    fps=args.fps,
                                )
                                continue
                            if k == "x":
                                session_abort = True
                            break
                        else:
                            break

    except FeedbackFault as exc:
        raise SystemExit(f"[反馈异常] {exc}。本次会话停止，请按现场流程处理。") from exc
    except KeyboardInterrupt:
        print("\n[rollout] Session interrupted by user.")
    finally:
        try:
            if leader is not None and leader.is_connected:
                leader.disconnect()
        except Exception as exc:
            print(f"[rollout] Warning during leader disconnect: {exc}")
        try:
            if robot.bus.is_connected:
                robot.disconnect()
            elif not robot.bus.log.closed:
                robot.bus.log.close()
        except Exception as exc:
            print(f"[rollout] Warning during disconnect: {exc}")
        client.close()

    s_cnt = sum(1 for r in session_results if r["outcome"] == "success")
    f_cnt = sum(1 for r in session_results if r["outcome"] == "fail")
    a_cnt = sum(1 for r in session_results if r["outcome"] == "abort")
    u_cnt = sum(1 for r in session_results if r["outcome"] not in ("success", "fail", "abort"))
    denom = s_cnt + f_cnt
    sr_val = round(100.0 * s_cnt / denom, 2) if denom > 0 else None
    sr_display = f"{s_cnt}/{denom} ({sr_val:.1f}%)" if sr_val is not None else "N/A"

    print("\n==================== Session Summary ====================")
    for r in session_results:
        print(
            f"  Ep {r['episode_index']:2d}/{num_episodes}: {r['outcome']:7s} | "
            f"steps={r['steps_executed']:3d} (human={r.get('human_steps', 0):3d}) | "
            f"infer={r['mean_infer_ms']:.1f}ms | dir={r['episode_dir']}"
        )
    print(
        f"Total={len(session_results)}/{num_episodes} | success={s_cnt}, fail={f_cnt}, abort={a_cnt}, unknown={u_cnt} | "
        f"Valid SR={sr_display} | rescue_pool={len(session_rescue_dirs)}"
    )

    if args.save_episode_dir is not None:
        summary_path = args.save_episode_dir / "session_summary.json"
        summary_obj = {
            "mode": mode_label,
            "guardadapt": bool(args.guardadapt),
            "episode_tag": args.episode_tag,
            "num_episodes_requested": num_episodes,
            "num_episodes_completed": len(session_results),
            "success": s_cnt,
            "fail": f_cnt,
            "abort": a_cnt,
            "unknown": u_cnt,
            "valid_sr_pct": sr_val,
            "rescue_dirs": session_rescue_dirs,
            "episodes": session_results,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        summary_path.write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")
        print(f"Saved session summary -> {summary_path}")


if __name__ == "__main__":
    raise SystemExit("Use run.sh")
