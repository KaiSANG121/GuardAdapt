"""Clean development observations and an independently accessed clean action-label pool."""
from functools import lru_cache
import json
import hashlib
from pathlib import Path

import numpy as np
from guard_adapt.runtime import ROOT
from guard_adapt.seal import load_seal
from libero_probe.variants import m0_episodes

M0 = ROOT / "outputs/libero_m0_m1_probe"
PUBLIC = M0 / "m0/data/dev_train"


@lru_cache(maxsize=1)
def roster():
    seal = load_seal()
    manifest = json.loads((M0 / "splits.json").read_text())
    rows = []
    for row in m0_episodes(manifest, "dev_train"):
        if row["perturbation_type"] != "clean":
            continue
        # Exclude sealed entries by metadata before opening either payload.
        if (row["variant_id"], row["init_index"]) in seal.sealed_clean_pairs:
            continue
        seal.check(row)
        meta = json.loads((PUBLIC / row["id"] / "episode.json").read_text())
        assert all(meta[k] == row[k] for k in ("id","split","init_index","variant_id","seed"))
        label = json.loads((M0 / "m0/audit/dev_train" / (row["id"] + ".json")).read_text())
        if label["success"] is True:
            rows.append((row, meta["prompt"], int(label["terminal_step"])))
    assert rows
    return rows


def _indices(n):
    # Sample without replacement, in rounds so short and long trajectories contribute.
    buckets = []
    for row, prompt, terminal in roster():
        ticks = list(range(0, terminal - 9, 5))
        ticks.sort(key=lambda t: hashlib.sha256(f'{row["id"]}/{t}'.encode()).digest())
        buckets.append(ticks)
    pairs = [(i, b[j]) for j in range(max(map(len,buckets))) for i,b in enumerate(buckets) if j < len(b)]
    if len(pairs) < n:
        raise ValueError(f"Only {len(pairs)} distinct eligible clean observations for {n} requested")
    return pairs[:n]


def _read(n, labelled):
    chosen = _indices(n)
    samples = {}
    for i in sorted({i for i,t in chosen}):
        row, prompt, _ = roster()[i]
        load_seal().check(row)
        with np.load(PUBLIC / row["id"] / "public.npz", allow_pickle=False) as data:
            time, front, wrist, state = (data[k] for k in ("t","front_rgb","wrist_rgb","proprio"))
            if labelled:
                actions = data["A_exec"]
            for ep, step in chosen:
                if ep != i:
                    continue
                j = int(np.searchsorted(time, step))
                assert time[j] == step
                obs = {"observation/image": front[j].copy(), "observation/wrist_image": wrist[j].copy(),
                       "observation/state":state[j].copy(), "prompt":prompt}
                samples[i,step] = (obs,actions[step:step+10].copy()) if labelled else obs
    return [samples[key] for key in chosen]


def clean_observations(n=100):
    return _read(n, False)


def clean_examples(n=100):
    return _read(n, True)


def sample_provenance(n):
    return [{"episode_id":roster()[i][0]["id"],"variant_id":roster()[i][0]["variant_id"],
             "init_index":roster()[i][0]["init_index"],"step":t} for i,t in _indices(n)]

