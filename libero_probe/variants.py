"""Preregister screening draws and freeze a variant-disjoint allocation."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import json
import re


CATEGORIES = {"Objects Layout": "layout", "Robot Initial States": "init_state",
              "Camera Viewpoints": "camera"}
PHASE1_COUNTS = {"layout": 14, "init_state": 11, "camera": 11}
SPLITS = {"dev_train": .60, "dev_cal": .15, "test_heldout": .25}
CAMERA_BOUNDS = {"yaw_deg": 45, "elevation_deg": 15, "distance_scale": [0.67, 1.65],
                 "endpoint_angles_deg": 10}


def digest(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def signed_magnitude(angle):
    return abs((angle + 180) % 360 - 180)


def camera_in_range(name):
    view = name.split("_view_", 1)[1].split("_initstate_", 1)[0]
    h, v, scale, a, b = map(int, view.split("_"))
    return (signed_magnitude(h) <= CAMERA_BOUNDS["yaw_deg"]
            and signed_magnitude(v) <= CAMERA_BOUNDS["elevation_deg"]
            and CAMERA_BOUNDS["distance_scale"][0] <= scale / 100 <= CAMERA_BOUNDS["distance_scale"][1]
            and max(signed_magnitude(a), signed_magnitude(b)) <= CAMERA_BOUNDS["endpoint_angles_deg"])


def candidates(classification, suite, categories=None, seed=20261120, *, screening_sample=True):
    groups = defaultdict(list)
    all_base = set()
    categories = set(PHASE1_COUNTS if categories is None else categories)
    for item in classification[suite]:
        subset = CATEGORIES.get(item["category"])
        if subset is None:
            continue
        name = item["name"]
        base = re.split(r"_view_|_add_|_moved_level|_level", name, maxsplit=1)[0]
        all_base.add(base)
        if subset not in categories or (subset == "camera" and not camera_in_range(name)):
            continue
        groups[(base, subset)].append(dict(suite=suite, base_task=base, name=name,
                 perturbation_type=subset, variant_id=f"{suite}/{name}",
                 classification_id=item["id"], published_difficulty=item["difficulty_level"]))
    if len(all_base) != 10:
        raise ValueError(f"Expected ten core tasks in {suite}, got {all_base}")
    result = []
    for base in sorted(all_base):
        if suite == "libero_10":
            result.append(dict(suite=suite, base_task=base, name=base, perturbation_type="clean",
                               variant_id=f"{suite}/{base}", classification_id=None, published_difficulty=None))
        for subset in sorted(categories):
            pool = sorted(groups[(base, subset)], key=lambda row: digest(seed, "screen", row["variant_id"]))
            count = min(PHASE1_COUNTS[subset], len(pool)) if screening_sample else len(pool)
            if suite == "libero_10" and count < (12 if subset == "layout" else 10):
                raise ValueError(f"Short {base}/{subset}: {count} distinct candidates.")
            result.extend(pool[:count])
    if len({r["variant_id"] for r in result}) != len(result):
        raise ValueError("Duplicate published variant")
    return result


def episode_key(stage, row, init_index, repeat=0):
    uid = digest(20261120, stage, row["variant_id"], init_index, repeat)
    return f"{stage}-{uid[:20]}", int(uid[20:28], 16) % (2**31 - 1)


def screening_episodes(rows):
    for row in rows:
        for init_index in range(10 if row["perturbation_type"] == "clean" else 1):
            uid, seed = episode_key("screen", row, init_index)
            yield dict(**row, init_index=init_index, seed=seed, id=uid)


def disjoint_allocation(rows, seed=20261120):
    """Controlled rounding across strata; preserve the global ratios, even for clean singletons."""
    ids = [r["variant_id"] for r in rows]
    if len(ids) != len(set(ids)) or len(ids) < 3:
        raise ValueError("Allocation requires distinct variants")
    names = tuple(SPLITS)
    fractions = [SPLITS[k] for k in names]
    target = [int(len(rows) * f) for f in fractions]
    remainder = len(rows) - sum(target)
    for i in sorted(range(3), key=lambda i: -(len(rows)*fractions[i]-target[i]))[:remainder]:
        target[i] += 1
    groups = defaultdict(list)
    for row in rows:
        groups[row["base_task"], row["perturbation_type"]].append(row)
    counts = {g: [int(len(rs)*f) for f in fractions] for g, rs in groups.items()}
    remaining = [target[i] - sum(c[i] for c in counts.values()) for i in range(3)]
    # Solve the small bipartite integer rounding problem: each stratum supplies its
    # residual variants, each split demands its exact global residual. No stratum
    # receives more than ceil(n*f) of a split.
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    groups_in_order = sorted(groups)
    n = len(groups_in_order)
    matrix = np.zeros((n + 3, n*3))
    rhs = []
    costs = []
    limits = []
    for j, g in enumerate(groups_in_order):
        size = len(groups[g])
        rhs.append(size - sum(counts[g]))
        for i in range(3):
            matrix[j,3*j+i] = matrix[n+i,3*j+i] = 1
            fraction = size*fractions[i] - counts[g][i]
            limits.append(int(fraction > 1e-9))
            costs.append(-fraction + int(digest(seed, g, i)[:8],16) / 2**32 * 1e-6)
    rhs += remaining
    # A singleton clean BDDL cannot be divided within its base task. Also round the
    # ten clean BDDLs (and each other perturbation family) as a group, so each set
    # receives its share even when other strata can satisfy the global totals alone.
    families = sorted({g[1] for g in groups})
    family_matrix = np.zeros((3*len(families),3*n))
    family_lo, family_hi = [], []
    for j, family in enumerate(families):
        indices = [k for k,g in enumerate(groups_in_order) if g[1] == family]
        total = sum(len(groups[groups_in_order[k]]) for k in indices)
        for i, share in enumerate(fractions):
            family_matrix[j*3+i,[3*k+i for k in indices]]=1
            base = sum(counts[groups_in_order[k]][i] for k in indices)
            family_lo.append(math.floor(total*share + 1e-9)-base)
            family_hi.append(math.ceil(total*share - 1e-9)-base)
    constraints = [LinearConstraint(matrix,rhs,rhs),
                   LinearConstraint(family_matrix,family_lo,family_hi)]
    solution = milp(costs, integrality=np.ones(3*n), bounds=Bounds(0, limits),
                    constraints=constraints)
    if not solution.success:
        raise RuntimeError(f"Variant allocation failed: {solution.message}")
    out = {k: [] for k in names}
    for j,g in enumerate(groups_in_order):
        rs = sorted(groups[g], key=lambda r: digest(seed, "allocation", r["variant_id"]))
        offset = 0
        for i,k in enumerate(names):
            take = counts[g][i] + round(solution.x[3*j+i])
            out[k].extend(rs[offset:offset+take])
            offset += take
        assert offset == len(rs)
    assert [len(out[k]) for k in names] == target
    return out

def _episode_draw(splits, split):
    """Cover every variant; use repeated fixed resets for prespecified held-out action comparisons."""
    base = []
    for row in splits[split]:
        indices = range(10,20) if row["perturbation_type"] == "clean" else [0]
        for init_index in indices:
            uid, seed = episode_key("m0", row, init_index)
            base.append(dict(**row, split=split, init_index=init_index, seed=seed,
                             policy_seed=seed, replicate=0, id=uid))
    yield from base
    if split != "test_heldout" or len(base) >= 150:
        return
    # Select additional perturbation variants round-robin over task/type, before any
    # rollouts or outcomes. Keep the physical reset seed and vary only policy noise.
    strata = defaultdict(list)
    for row in base:
        if row["perturbation_type"] != "clean":
            strata[row["base_task"],row["perturbation_type"]].append(row)
    for rows in strata.values():
        rows.sort(key=lambda r:digest("replicate-order",r["variant_id"]))
    ordering = sorted(strata,key=lambda k:digest("heldout-replicate-stratum",k))
    needed = 150-len(base)
    max_len = max(map(len,strata.values()),default=0)
    for index in range(max_len):
        for key in ordering:
            if index >= len(strata[key]):
                continue
            original = strata[key][index]
            uid, policy_seed = episode_key("m0-repeat",original,original["init_index"])
            yield dict(original,id=uid,policy_seed=policy_seed,replicate=1,
                       matched_reset_episode_id=original["id"])
            needed -= 1
            if needed==0:
                return


def paired_schedule_record(rows):
    return [{k:r[k] for k in ("id","variant_id","init_index","seed","policy_seed","replicate")} for r in rows]


def m0_episodes(splits, split):
    draw = list(_episode_draw(splits,split))
    if split=="test_heldout" and "paired_heldout_episodes" in splits:
        if paired_schedule_record(draw) != splits["paired_heldout_episodes"]:
            raise RuntimeError("Held-out trial schedule differs from the frozen allocation")
    yield from draw


def m1_training_episodes(splits):
    """280 fixed base streams, 120 of them repeated with local action perturbations."""
    train = splits["dev_train"]
    ids = {r["variant_id"] for r in train}
    other = {r["variant_id"] for k in ("dev_cal","test_heldout") for r in splits[k]}
    if not train or len(ids)!=len(train) or ids & other:
        raise ValueError("Invalid dev_train split for zero-label rollout collection")
    streams = []
    cycle = 0
    while len(streams) < 280:
        for row in sorted(train,key=lambda r:digest("m1-training-cycle",cycle,r["variant_id"])):
            init_index = (0 if row["perturbation_type"]=="layout" else
                          int(digest("initial",cycle,row["variant_id"])[:8],16)%50)
            stream, seed = episode_key("gpsi",row,init_index,cycle)
            streams.append(dict(**row, split="dev_train", stream_id=stream,
                                init_index=init_index, seed=seed))
            if len(streams) == 280:
                break
        cycle += 1
    for row in streams:
        yield dict(**row, cohort="on_policy",id=row["stream_id"]+"-base")
    for row in sorted(streams,key=lambda r:digest("matched-exploration",r["stream_id"]))[:120]:
        yield dict(**row, cohort="exploration",id=row["stream_id"]+"-explore")
