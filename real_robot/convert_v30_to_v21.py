#!/usr/bin/env python3
"""Convert a LeRobot v3.0 dataset to LeRobot v2.1 (640x480 H.264 @ 20fps) for openpi 0.1.0."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import av
import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lerobot.common.datasets.compute_stats import get_feature_stats, sample_indices
from lerobot.common.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_PARQUET_PATH,
    DEFAULT_VIDEO_PATH,
    get_hf_features_from_features,
    write_episode,
    write_episode_stats,
    write_info,
    write_task,
)
from lerobot.common.datasets.video_utils import get_video_info


SRC_ROOT = pathlib.Path("/home/kaisang/datasets/nexarm_drawer_50")
OUT_ROOT = pathlib.Path("/home/kaisang/datasets/nexarm_drawer_50_v21")
CAMERAS = ["observation.images.front", "observation.images.wrist"]
FPS = 20
WIDTH = 640
HEIGHT = 480


def load_v30_tables(src_root: pathlib.Path):
    info = json.loads((src_root / "meta/info.json").read_text())
    data_files = sorted((src_root / "data").rglob("*.parquet"))
    ep_files = sorted((src_root / "meta/episodes").rglob("*.parquet"))

    df = pd.concat([pq.read_table(f).to_pandas() for f in data_files], ignore_index=True)
    df = df.sort_values("index").reset_index(drop=True)

    ep_df = pd.concat([pq.read_table(f).to_pandas() for f in ep_files], ignore_index=True)
    ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)

    tasks_df = pq.read_table(src_root / "meta/tasks.parquet").to_pandas()
    if "task" in tasks_df.columns:
        task_rows = [(int(r["task_index"]), str(r["task"])) for _, r in tasks_df.iterrows()]
    else:
        task_rows = [(int(r["task_index"]), str(idx)) for idx, r in tasks_df.iterrows()]
    task_rows.sort(key=lambda x: x[0])

    assert len(df) == info["total_frames"] == 24828, f"Frame mismatch: {len(df)} vs {info[total_frames]}"
    assert len(ep_df) == info["total_episodes"] == 50, f"Ep mismatch: {len(ep_df)} vs {info[total_episodes]}"
    return info, df, ep_df, task_rows


def split_and_encode_camera(
    src_root: pathlib.Path,
    out_root: pathlib.Path,
    cam: str,
    ep_ranges: list[tuple[int, int, int]],
    total_expected_frames: int,
) -> dict[int, dict[str, np.ndarray]]:
    """Decode v3.0 videos for one camera, split per episode into libx264 mp4, and compute image stats."""
    vfiles = sorted((src_root / "videos" / cam).rglob("*.mp4"))
    assert vfiles, f"No video files found for {cam}"

    def frame_stream():
        for vp in vfiles:
            with av.open(str(vp)) as container:
                for frame in container.decode(video=0):
                    yield frame.to_ndarray(format="rgb24")

    it = frame_stream()
    cam_stats: dict[int, dict[str, np.ndarray]] = {}
    decoded_total = 0

    for ep, f0, f1 in ep_ranges:
        assert f0 == decoded_total, f"Non-contiguous index at ep {ep}: {f0} vs {decoded_total}"
        length = f1 - f0
        sample_set = set(sample_indices(length))
        sampled_chw = []

        out_mp4 = out_root / DEFAULT_VIDEO_PATH.format(episode_chunk=0, video_key=cam, episode_index=ep)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-g",
            "4",
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        for local_i in range(length):
            try:
                rgb = next(it)
            except StopIteration as exc:
                proc.kill()
                raise RuntimeError(f"{cam}: unexpected EOF at ep {ep} frame {local_i}") from exc
            if rgb.shape != (HEIGHT, WIDTH, 3):
                proc.kill()
                raise RuntimeError(f"{cam}: unexpected shape {rgb.shape}")
            proc.stdin.write(rgb.tobytes())
            if local_i in sample_set:
                sampled_chw.append(np.transpose(rgb, (2, 0, 1)))
            decoded_total += 1

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed for {out_mp4} (rc={rc}): {stderr}")

        arr = np.stack(sampled_chw, axis=0)  # (K, 3, H, W) uint8
        raw_stats = get_feature_stats(arr, axis=(0, 2, 3), keepdims=True)
        cam_stats[ep] = {
            k: v if k == "count" else np.squeeze(v / 255.0, axis=0)
            for k, v in raw_stats.items()
        }

    leftover = sum(1 for _ in it)
    assert leftover == 0, f"{cam}: {leftover} trailing frames after ep_ranges"
    assert decoded_total == total_expected_frames, f"{cam}: {decoded_total} != {total_expected_frames}"
    print(f"[{cam}] split & encoded {len(ep_ranges)} episodes ({decoded_total} frames) OK")
    return cam_stats


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    (OUT_ROOT / "meta").mkdir(parents=True, exist_ok=True)

    info_v30, df, ep_df, task_rows = load_v30_tables(SRC_ROOT)
    ep_ranges = [
        (int(r["episode_index"]), int(r["dataset_from_index"]), int(r["dataset_to_index"]))
        for _, r in ep_df.iterrows()
    ]

    all_cam_stats = {
        cam: split_and_encode_camera(SRC_ROOT, OUT_ROOT, cam, ep_ranges, len(df))
        for cam in CAMERAS
    }

    ep0_front = OUT_ROOT / DEFAULT_VIDEO_PATH.format(
        episode_chunk=0, video_key="observation.images.front", episode_index=0
    )
    ep0_wrist = OUT_ROOT / DEFAULT_VIDEO_PATH.format(
        episode_chunk=0, video_key="observation.images.wrist", episode_index=0
    )

    joint_names = list(info_v30["features"]["action"]["names"])
    features = {
        "action": {
            "dtype": "float32",
            "shape": (6,),
            "names": joint_names,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (6,),
            "names": joint_names,
        },
        "observation.images.front": {
            "dtype": "video",
            "shape": (HEIGHT, WIDTH, 3),
            "names": ["height", "width", "channels"],
            "info": get_video_info(ep0_front),
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (HEIGHT, WIDTH, 3),
            "names": ["height", "width", "channels"],
            "info": get_video_info(ep0_wrist),
        },
        "timestamp": {"dtype": "float32", "shape": (1,), "names": None},
        "frame_index": {"dtype": "int64", "shape": (1,), "names": None},
        "episode_index": {"dtype": "int64", "shape": (1,), "names": None},
        "index": {"dtype": "int64", "shape": (1,), "names": None},
        "task_index": {"dtype": "int64", "shape": (1,), "names": None},
    }
    hf_features = get_hf_features_from_features(features)

    for task_index, task_str in task_rows:
        write_task(task_index, task_str, OUT_ROOT)

    for _, ep_row in ep_df.iterrows():
        ep = int(ep_row["episode_index"])
        length = int(ep_row["length"])
        ep_tasks = [str(t) for t in ep_row["tasks"]]

        g = df[df["episode_index"] == ep].sort_values("frame_index").reset_index(drop=True)
        assert len(g) == length, f"ep {ep} len mismatch: {len(g)} vs {length}"

        ts = g["timestamp"].to_numpy(dtype=np.float32)
        expected_ts = np.arange(length, dtype=np.float32) / float(FPS)
        assert float(np.max(np.abs(ts - expected_ts))) < 1e-4, f"ep {ep} timestamp drift"

        action_arr = np.stack(g["action"].to_numpy()).astype(np.float32)
        state_arr = np.stack(g["observation.state"].to_numpy()).astype(np.float32)
        frame_idx_arr = g["frame_index"].to_numpy(dtype=np.int64)
        ep_idx_arr = g["episode_index"].to_numpy(dtype=np.int64)
        idx_arr = g["index"].to_numpy(dtype=np.int64)
        task_idx_arr = g["task_index"].to_numpy(dtype=np.int64)

        ep_dict = {
            "action": action_arr,
            "observation.state": state_arr,
            "timestamp": ts,
            "frame_index": frame_idx_arr,
            "episode_index": ep_idx_arr,
            "index": idx_arr,
            "task_index": task_idx_arr,
        }
        ep_ds = datasets.Dataset.from_dict(ep_dict, features=hf_features, split="train")
        ep_parquet = OUT_ROOT / DEFAULT_PARQUET_PATH.format(episode_chunk=0, episode_index=ep)
        ep_parquet.parent.mkdir(parents=True, exist_ok=True)
        ep_ds.to_parquet(ep_parquet)

        write_episode({"episode_index": ep, "tasks": ep_tasks, "length": length}, OUT_ROOT)

        ep_stats = {}
        for key, arr in ep_dict.items():
            ep_stats[key] = get_feature_stats(arr, axis=0, keepdims=(arr.ndim == 1))
        for cam in CAMERAS:
            ep_stats[cam] = all_cam_stats[cam][ep]
        write_episode_stats(ep, ep_stats, OUT_ROOT)

    info_v21 = {
        "codebase_version": "v2.1",
        "robot_type": info_v30.get("robot_type", "nexarm_follower"),
        "total_episodes": len(ep_df),
        "total_frames": len(df),
        "total_tasks": len(task_rows),
        "total_videos": len(ep_df) * len(CAMERAS),
        "total_chunks": 1,
        "chunks_size": DEFAULT_CHUNK_SIZE,
        "fps": FPS,
        "splits": {"train": f"0:{len(ep_df)}"},
        "data_path": DEFAULT_PARQUET_PATH,
        "video_path": DEFAULT_VIDEO_PATH,
        "features": features,
    }
    write_info(info_v21, OUT_ROOT)
    print(f"CONVERSION_DONE: {OUT_ROOT} (episodes={len(ep_df)}, frames={len(df)})")


if __name__ == "__main__":
    main()
