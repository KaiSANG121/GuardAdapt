"""Simulate fixed-horizon episodes. The online loop only sees two images and robot proprioception."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np

from transport import LocalPolicy
from variants import candidates, screening_episodes, m0_episodes, m1_training_episodes

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "outputs/libero_m0_m1_probe"
INDEX = ROOT / "vendor/LIBERO-plus/libero/libero/benchmark/task_classification.json"
HORIZON = {"libero_10": 520, "libero_spatial": 220, "libero_goal": 300}
DUMMY = [0.] * 6 + [-1.]
FEATURES = ("z_mean", "z_last", "z_mid_mean", "z_minus4_mean")


def dump_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as handle:
        json.dump(record, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def init_env(row):
    from sim_variants import make_env, reset_variant
    random.seed(row["seed"])
    np.random.seed(row["seed"])
    env, prompt = make_env(row["suite"], row["name"], resolution=256)
    try:
        raw = reset_variant(env, row["suite"], row["name"], row["init_index"], row["seed"])
        for _ in range(10):
            raw = env.step(DUMMY)[0]
    except BaseException:
        env.close()
        raise
    return env, prompt, raw


def fingerprint(observation):
    h = hashlib.sha256()
    for k in ("observation/state", "observation/image", "observation/wrist_image"):
        h.update(np.ascontiguousarray(observation[k]).tobytes())
    return h.hexdigest()


def explored_chunk(row, chunk, t, horizon):
    """One uniformly chosen block per group of five, using a separate RNG stream."""
    block = t//5
    group, offset = divmod(block,5)
    rng = np.random.default_rng([row["seed"],group,92119])
    size = min(5, horizon//5 - group*5)
    if size <= 0 or offset != rng.integers(size):
        return chunk, False
    std = np.array([.10,.10,.10,.06,.06,.06])
    # Pad with two additional independent noise samples for a centered width-3
    # average at the edges. The supplied sigmas refer to the unsmoothed draws.
    raw = rng.normal(0,std,size=(len(chunk)+2,6))
    smooth = (raw[:-2]+raw[1:-1]+raw[2:])/3
    applied = chunk.copy()
    applied[:,:6] += smooth.astype(applied.dtype)
    return applied, True


def simulate(row, policy, destination, features):
    from sim_variants import public_observation
    folder = destination / row["id"]
    if (folder/"episode.json").exists():
        if not (folder/"public.npz").is_file():
            raise RuntimeError(f"Missing committed actions for {row['id']}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    env, prompt, raw = init_env(row)
    digests = []
    perturbed_steps = []
    traces = {k: [] for k in ("t","A_exec","front_rgb","wrist_rgb","proprio")}
    if features:
        traces.update({k: [] for k in (*FEATURES, "A_chunk")})
    try:
        horizon = HORIZON[row["suite"]]
        for t in range(0, horizon + int(features), 5):
            obs = public_observation(raw, prompt)
            noise = np.random.default_rng([row.get("policy_seed",row["seed"]), t]).standard_normal((10,32), dtype=np.float32)
            res = policy.sample(obs, noise)
            traces["t"].append(t)
            digests.append(fingerprint(obs))
            traces["front_rgb"].append(obs["observation/image"])
            traces["wrist_rgb"].append(obs["observation/wrist_image"])
            traces["proprio"].append(obs["observation/state"])
            chunk = res["actions"]
            if features:
                for k in FEATURES:
                    traces[k].append(res[k])
                traces["A_chunk"].append(chunk)
            if t == horizon:
                break
            if row.get("cohort") == "exploration":
                chunk, perturbed = explored_chunk(row, chunk, t, horizon)
                if perturbed:
                    perturbed_steps.append(t)
            for action in chunk[:5]:
                traces["A_exec"].append(action.copy())
                # Reward, success, simulator state and info never enter the online controller.
                raw = env.step(action.tolist())[0]
    finally:
        env.close()
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as f:
        np.savez_compressed(f, **traces)
    os.replace(f.name, folder/"public.npz")
    metadata = dict(**row, prompt=prompt, horizon=horizon, public_sha256=digests)
    if "cohort" in row:
        metadata["perturbed_block_start_steps"] = perturbed_steps
    dump_json(folder/"episode.json", metadata)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen","m0","m1-data"))
    parser.add_argument("--suite", default="libero_10", choices=HORIZON)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--categories", nargs="+", choices=("layout","camera","init_state"))
    parser.add_argument("--split", choices=("dev_train","dev_cal","test_heldout"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        parser.error("invalid shard index")
    manifest = json.loads((OUT/"env_manifest.json").read_text())
    if manifest["step_1_status"] != "passed":
        raise RuntimeError("Phase 0 has not passed")
    if args.stage == "screen":
        pool = (json.loads(args.supplement.read_text()) if args.supplement else
                candidates(json.loads(INDEX.read_text()), args.suite, args.categories))
        rows = screening_episodes(pool)
        destination = OUT / "screening/data"
    elif args.stage == "m1-data":
        unit = json.loads((OUT/"m1/unit_test_result.json").read_text())
        m0 = json.loads((OUT/"m0/m0_summary.json").read_text())
        if unit["passed"] is not True or m0["gate"]["selected"] not in ("P-Linear","P-Distill"):
            raise RuntimeError("M1 data collection requires passed ODE checks and a selected dev_cal probe")
        if hashlib.sha256((OUT/"splits.json").read_bytes()).hexdigest() != m0["splits_sha256"]:
            raise RuntimeError("Split manifest changed after M0")
        rows = m1_training_episodes(json.loads((OUT/"splits.json").read_text()))
        destination = OUT/"m1/data/dev_train"
    else:
        if args.split=="test_heldout":
            freeze=json.loads((OUT/"m0/development_fit.json").read_text())
            if freeze["decision_split"] != "dev_cal" or freeze["splits_sha256"] != hashlib.sha256((OUT/"splits.json").read_bytes()).hexdigest():
                raise RuntimeError("Held-out rollouts require a matching dev_cal selection freeze")
        if not args.split:
            parser.error("M0 requires a frozen split")
        rows = m0_episodes(json.loads((OUT/"splits.json").read_text()), args.split)
        destination = OUT / "m0/data" / args.split
    jobs = [r for i,r in enumerate(rows) if i % args.num_shards == args.shard
            and not (destination/r["id"]/"episode.json").exists()]
    if not jobs:
        return
    policy = LocalPolicy(manifest["policy"]["checkpoint_path"], features=args.stage!="screen")
    try:
        for i,row in enumerate(jobs):
            simulate(row, policy, destination, features=args.stage!="screen")
            print(f"{i+1}/{len(jobs)} {row['id']} {row['variant_id']}", flush=True)
    finally:
        policy.close()


if __name__ == "__main__":
    main()
