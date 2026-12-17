#!/usr/bin/env python3
"""Resumable parallel HTTPS downloader for openpi-assets/checkpoints/pi05_base from GCS."""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
import urllib.parse
import urllib.request

BUCKET = "openpi-assets"
PREFIX = "checkpoints/pi05_base/"
DEST_ROOT = pathlib.Path("/home/kaisang/GuardAdapt/checkpoints/openpi/openpi-assets/checkpoints/pi05_base")
CHUNK_SIZE = 16 * 1024 * 1024  # 16 MiB
WORKERS = 8


def list_gcs_objects() -> list[dict]:
    items: list[dict] = []
    page_token = None
    while True:
        params = {"prefix": PREFIX}
        if page_token:
            params["pageToken"] = page_token
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items.extend(data.get("items", []))
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return [it for it in items if not it["name"].endswith("/")]


def md5_base64(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(blk)
    return base64.b64encode(h.digest()).decode("ascii")


def fetch_range(url: str, start: int, end: int, part_path: pathlib.Path, lock: threading.Lock) -> int:
    last_err = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "curl/8"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            expected_len = end - start + 1
            if len(data) != expected_len:
                raise IOError(f"Short read {len(data)} != {expected_len}")
            with lock:
                with part_path.open("r+b") as f:
                    f.seek(start)
                    f.write(data)
            return len(data)
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Failed range {start}-{end} for {url}: {last_err}")


def download_object(obj: dict, idx: int, total_files: int, global_bytes_done: list[int], total_bytes: int, t_start: float) -> None:
    rel = obj["name"][len(PREFIX):]
    dest = DEST_ROOT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = int(obj["size"])
    expected_md5 = obj.get("md5Hash")

    if dest.is_file() and dest.stat().st_size == size:
        if not expected_md5 or md5_base64(dest) == expected_md5:
            global_bytes_done[0] += size
            print(f"[{idx}/{total_files}] SKIP (verified): {rel} ({size / 1048576:.2f} MiB)")
            return

    obj_name = obj["name"]; media_url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(obj_name)}"
    part = dest.with_name(dest.name + ".part")
    if size == 0:
        dest.write_bytes(b"")
        print(f"[{idx}/{total_files}] DONE empty: {rel}")
        return

    if size < 32 * 1024 * 1024:
        last_err = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(media_url, headers={"User-Agent": "curl/8"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != size:
                    raise IOError(f"Size mismatch {len(data)} != {size}")
                part.write_bytes(data)
                break
            except Exception as e:
                last_err = e
                time.sleep(min(2 ** attempt, 15))
        else:
            raise RuntimeError(f"Failed downloading {rel}: {last_err}")
    else:
        with part.open("wb") as f:
            f.truncate(size)
        ranges = [(s, min(s + CHUNK_SIZE - 1, size - 1)) for s in range(0, size, CHUNK_SIZE)]
        lock = threading.Lock()
        done_file = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(fetch_range, media_url, s, e, part, lock) for s, e in ranges]
            for fut in concurrent.futures.as_completed(futs):
                n = fut.result()
                done_file += n
                global_bytes_done[0] += n
                elapsed = max(time.time() - t_start, 1e-3)
                rate = global_bytes_done[0] / 1048576 / elapsed
                eta_s = (total_bytes - global_bytes_done[0]) / max(global_bytes_done[0] / elapsed, 1.0)
                if done_file == size or (done_file // (128 * 1024 * 1024)) != ((done_file - n) // (128 * 1024 * 1024)):
                    print(
                        f"  [{idx}/{total_files}] {rel}: {done_file / 1048576:.0f}/{size / 1048576:.0f} MiB | "
                        f"total {global_bytes_done[0] / 1e9:.2f}/{total_bytes / 1e9:.2f} GB | "
                        f"avg {rate:.2f} MiB/s | ETA {eta_s / 60:.1f} min"
                    )
        if done_file != size:
            raise RuntimeError(f"Incomplete download for {rel}: {done_file} != {size}")

    if size < 32 * 1024 * 1024:
        global_bytes_done[0] += size

    actual_md5 = md5_base64(part)
    if expected_md5 and actual_md5 != expected_md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 mismatch on {rel}: got {actual_md5} != {expected_md5}")

    os.replace(part, dest)
    print(f"[{idx}/{total_files}] OK: {rel} ({size / 1048576:.2f} MiB, md5={actual_md5})")


def main() -> None:
    DEST_ROOT.mkdir(parents=True, exist_ok=True)
    objs = list_gcs_objects()
    objs.sort(key=lambda o: int(o["size"]))
    total_bytes = sum(int(o["size"]) for o in objs)
    print(f"Found {len(objs)} files in gs://{BUCKET}/{PREFIX}, total={total_bytes / 1e9:.2f} GB ({total_bytes} bytes)")
    t_start = time.time()
    global_bytes_done = [0]
    for i, obj in enumerate(objs, 1):
        download_object(obj, i, len(objs), global_bytes_done, total_bytes, t_start)

    # Final full verification pass
    for obj in objs:
        rel = obj["name"][len(PREFIX):]
        dest = DEST_ROOT / rel
        assert dest.is_file() and dest.stat().st_size == int(obj["size"]), f"Missing/size mismatch: {dest}"
        if obj.get("md5Hash"):
            assert md5_base64(dest) == obj["md5Hash"], f"MD5 mismatch: {dest}"
    elapsed = time.time() - t_start
    print(f"ALL {len(objs)} FILES VERIFIED OK in {elapsed / 60:.2f} min -> {DEST_ROOT}")


if __name__ == "__main__":
    main()
