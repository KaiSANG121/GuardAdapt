#!/usr/bin/env python3
"""Verify merged pi0.5 NexArm PyTorch checkpoint on Ubuntu RTX 4060 Ti with real Episode 0 frames."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, "/home/kaisang/GuardAdapt/real_robot")
import nexarm_policy  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402


def read_video_frame_rgb(mp4_path: pathlib.Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {mp4_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def main() -> None:
    ckpt_dir = pathlib.Path("/home/kaisang/GuardAdapt/checkpoints/pi05_nexarm_drawer_run1_final")
    ds_dir = pathlib.Path("/home/kaisang/datasets/nexarm_drawer_50_v21")
    ep_pq = ds_dir / "data" / "chunk-000" / "episode_000000.parquet"
    front_mp4 = ds_dir / "videos" / "chunk-000" / "observation.images.front" / "episode_000000.mp4"
    wrist_mp4 = ds_dir / "videos" / "chunk-000" / "observation.images.wrist" / "episode_000000.mp4"
    tasks_jsonl = ds_dir / "meta" / "tasks.jsonl"

    prompt = json.loads(tasks_jsonl.read_text(encoding="utf-8").splitlines()[0])["task"]
    table = pq.read_table(str(ep_pq))
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    num_frames = len(states)
    print(f"Episode 0 frames={num_frames}, prompt={prompt!r}")

    cfg = nexarm_policy.build_nexarm_infer_config(exp_name="run1_final", pytorch_compile_mode=None)
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    policy = _policy_config.create_trained_policy(
        cfg,
        ckpt_dir,
        default_prompt=prompt,
        pytorch_device="cuda",
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"Loaded policy on CUDA in {load_s:.2f}s | allocated={alloc_gb:.2f} GiB | peak_after_load={peak_gb:.2f} GiB")

    # Test frames 0, 100, 200 (clamped if episode shorter)
    test_indices = [idx for idx in (0, 100, 200) if idx + 20 <= num_frames]
    obs_list = []
    gt_chunks = []
    for idx in test_indices:
        obs = {
            "observation/image": read_video_frame_rgb(front_mp4, idx),
            "observation/wrist_image": read_video_frame_rgb(wrist_mp4, idx),
            "observation/state": states[idx],
            "prompt": prompt,
        }
        obs_list.append(obs)
        gt_chunks.append(actions[idx : idx + 20])

    # Warmup on frame 0
    _ = policy.infer(obs_list[0])
    torch.cuda.synchronize()

    # Timed runs (5 iterations across test frames)
    torch.cuda.reset_peak_memory_stats()
    latencies_ms = []
    preds = []
    for run_i in range(5):
        obs = obs_list[run_i % len(obs_list)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = policy.infer(obs)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        if run_i < len(obs_list):
            preds.append(np.asarray(out["actions"], dtype=np.float32))

    peak_infer_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
    lat_arr = np.asarray(latencies_ms)
    print(
        f"GPU Latency (20-step chunk, 5 runs): mean={lat_arr.mean():.1f} ms, "
        f"p95={np.percentile(lat_arr, 95):.1f} ms, min={lat_arr.min():.1f} ms, max={lat_arr.max():.1f} ms"
    )
    print(f"Peak GPU VRAM during inference: allocated={peak_infer_gb:.2f} GiB, reserved={reserved_gb:.2f} GiB")

    # Accuracy vs ground-truth 20-step chunk
    all_mae = []
    for idx, pred, gt in zip(test_indices, preds, gt_chunks, strict=True):
        assert pred.shape == (20, 6), f"Unexpected action shape: {pred.shape}"
        assert np.isfinite(pred).all(), f"Non-finite action at frame {idx}"
        err = np.abs(pred - gt)
        mae_per_joint = err.mean(axis=0)
        max_per_joint = err.max(axis=0)
        all_mae.append(err.mean())
        print(
            f"Frame {idx:3d}: mean_MAE={err.mean():.4f} | "
            f"joint_MAE={np.round(mae_per_joint, 4).tolist()} | "
            f"joint_MAX={np.round(max_per_joint, 4).tolist()}"
        )
        print(f"  pred[0]={np.round(pred[0], 4).tolist()} | gt[0]={np.round(gt[0], 4).tolist()}")

    overall_mae = float(np.mean(all_mae))
    print(f"OVERALL Episode 0 MAE across {test_indices}: {overall_mae:.4f}")
    assert overall_mae < 100.0, f"Unexpectedly high MAE on training Episode 0: {overall_mae}"
    print("GPU INFERENCE VERIFICATION PASSED.")


if __name__ == "__main__":
    main()
