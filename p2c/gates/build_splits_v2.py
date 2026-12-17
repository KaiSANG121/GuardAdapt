"""Freeze a metadata-only LIBERO-10 split and validate development reset requests."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "libero_probe"
OLD = ROOT / "outputs/libero_m0_m1_probe"
PLUS = PROBE / "vendor/LIBERO-plus/libero/libero"
ORIGINAL = PROBE / "vendor/LIBERO-openpi/libero/libero"
OUT = ROOT / "outputs/p2c_gate_a/phase0/splits_v2.json"
SEED = 20261121
SUITE = "libero_10"
CATEGORIES = {"Camera Viewpoints": "camera", "Objects Layout": "layout", "Robot Initial States": "init_state"}
QUOTAS = {"test_sealed": {"camera": 100, "layout": 80, "init_state": 80},
          "dev_extra": {"camera": 80, "layout": 60, "init_state": 40}}
SOURCES = ("old_test_heldout", "dev_extra", "dev_cal", "dev_overflow")
IDENTITY = ("id", "variant_id", "suite", "name", "base_task", "perturbation_type", "init_index", "seed")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return digest_bytes(canonical(obj))


def rank(stage, value):
    return digest([SEED, stage, value])


def read_json(path):
    return json.loads(path.read_text())


def file_sha(path):
    return digest_bytes(path.read_bytes())


def stratified_take(pool, counts, stage):
    """Largest remainder allocates each family quota proportionally among available tasks."""
    by_task = defaultdict(list)
    for row in pool:
        by_task[row["perturbation_type"], row["base_task"]].append(row)
    chosen = []
    for family, quota in counts.items():
        groups = {task: rows for (category, task), rows in by_task.items() if category == family}
        total = sum(map(len, groups.values()))
        if total < quota:
            raise ValueError(f"{stage}/{family} has only {total} candidates for {quota} places")
        n = {task: quota * len(rows) // total for task, rows in groups.items()}
        remainder_order = sorted(groups, key=lambda task: (
            -(quota * len(groups[task]) % total), rank(stage + "/remainder", [family, task])))
        for task in remainder_order[:quota - sum(n.values())]:
            n[task] += 1
        for task, rows in sorted(groups.items()):
            permuted = sorted(rows, key=lambda r: rank(stage + "/order", r["variant_id"]))
            chosen.extend(permuted[:n[task]])
    ids = {row["variant_id"] for row in chosen}
    return chosen, [row for row in pool if row["variant_id"] not in ids]


def decorate(row, source, index=0):
    # No seed or runnable episode ID is assigned to a sealed instance.
    result = dict(row, init_index=index, init_state_id=index, source_split=source)
    result["instance_id"] = f'{row["variant_id"]}#init={index}'
    if source != "test_sealed":
        h = rank("dev-episode", [row["variant_id"], index])
        result.update(id="p2c-" + h[:20], seed=int(h[20:28], 16) % (2**31 - 1),
                      policy_seed=int(h[28:36], 16) % (2**31 - 1))
    return result


def physical_id(row):
    """Match the legacy physical-identity hash, including canonical camera angles."""
    base, sep, view = row["name"].partition("_view_")
    pars, _, robot = (view if sep else "0_0_100_0_0_initstate_0").partition("_initstate_")
    yaw, elev, scale, tip_yaw, tip_elev = map(int, pars.split("_"))
    setting = (yaw % 360, elev % 360, scale, tip_yaw % 360, tip_elev % 360, int(robot))
    path = PLUS / "bddl_files" / SUITE / (base + ".bddl")
    source_hash = file_sha(path)
    return source_hash, digest_bytes(f"{source_hash}/{setting}".encode())


def published_remaining(classification, used, clean_tasks):
    candidates = []
    seen = {r["physical_instance_sha256"]: r["variant_id"] for r in used}
    excluded_aliases = []
    old_names = {r["name"] for r in used}
    for item in classification[SUITE]:
        family, name = CATEGORIES.get(item["category"]), item["name"]
        if not family or name in old_names:
            continue
        matches = [base for base in clean_tasks if name.startswith(base + "_")]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous base task for {name}: {matches}")
        row = dict(name=name, base_task=matches[0], variant_id=f"{SUITE}/{name}", suite=SUITE,
                   classification_id=item["id"], perturbation_type=family,
                   published_difficulty=item["difficulty_level"])
        bddl, physical = physical_id(row)
        if physical in seen:
            excluded_aliases.append({"variant_id": row["variant_id"], "alias_of": seen[physical]})
            continue
        row.update(bddl_sha256=bddl, physical_instance_sha256=physical)
        seen[physical] = row["variant_id"]
        candidates.append(row)
    return candidates, excluded_aliases

def official_reset_count(path):
    """Read only the serialized NumPy 2-D shape metadata from the official torch archive."""
    import pickletools
    import zipfile

    with zipfile.ZipFile(path) as archive:
        [data] = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        with archive.open(data) as handle:
            ops = iter(pickletools.genops(handle))
            for op, arg, _ in ops:
                if op.name != "MARK":
                    continue
                version, n, width, shape_op = [next(ops) for _ in range(4)]
                if (version[1] == 1 and type(n[1]) == type(width[1]) == int and
                        min(n[1], width[1]) > 0 and shape_op[0].name == "TUPLE2"):
                    return n[1]
                break
    raise ValueError(f"Unsupported shape metadata for {path}")


def old_development(old, used):
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from libero_probe.variants import m0_episodes, m1_training_episodes

    by_variant = {r["variant_id"]: r for r in used}
    schedules = {k: list(m0_episodes(old, k)) for k in ("dev_train", "dev_cal", "test_heldout")}
    prior_clean = defaultdict(set)

    def observe(row):
        if row["variant_id"] not in by_variant:
            raise ValueError(f"Previously executed LIBERO-10 variant outside splits: {row['variant_id']}")
        if by_variant[row["variant_id"]]["perturbation_type"] == "clean":
            prior_clean[row["variant_id"]].add(row["init_index"])

    for rows in (*schedules.values(), old["screening"]["screening_episodes"], m1_training_episodes(old)):
        for row in rows:
            if row["variant_id"].startswith(SUITE + "/"):
                observe(row)
    metadata_counts = Counter()
    for stage in ("screening", "m0", "m1"):
        for path in sorted((OLD / stage).rglob("episode.json")):
            record = read_json(path)
            if record.get("suite") == SUITE:
                observe(record)
                metadata_counts[stage] += 1

    development = {}
    for name, source in (("dev_cal", "dev_cal"), ("test_heldout", "old_test_heldout")):
        development[source] = []
        for row in schedules[name]:
            if row["suite"] != SUITE:
                raise ValueError("Legacy development schedule contains a foreign suite")
            record = read_json(OLD / "m0/data" / name / row["id"] / "episode.json")
            if any(record.get(k) != row[k] for k in (*IDENTITY, "policy_seed")):
                raise ValueError(f"Mismatch between old schedule and recorded reset for {row['id']}")
            development[source].append(dict(row, source_split=source, init_state_id=row["init_index"],
                                           instance_id=f'{row["variant_id"]}#init={row["init_index"]}'))
    return development, prior_clean, dict(metadata_counts)


def freeze_clean(clean, prior):
    sealed = []
    provenance = {}
    for row in sorted(clean, key=lambda r: r["variant_id"]):
        vid, name = row["variant_id"], row["name"]
        f = ORIGINAL / "init_files" / SUITE / (name + ".pruned_init")
        total = official_reset_count(f)
        unavailable = prior[vid]
        candidates = sorted(set(range(total)) - unavailable, key=lambda j: rank("clean", [vid, j]))
        if len(candidates) < 3 or not set(range(20)) <= unavailable:
            raise ValueError(f"Insufficient clean coverage or unexpected legacy usage for {vid}")
        provenance[vid] = {"official_reset_count": total, "init_archive_sha256": file_sha(f),
                           "excluded_init_indices": sorted(unavailable)}
        sealed.extend(decorate(row, "test_sealed", j) for j in candidates[:3])
    return sealed, provenance


def build():
    path = OLD / "splits.json"
    classification_path = PLUS / "benchmark/task_classification.json"
    old, classification = read_json(path), read_json(classification_path)
    cls_sha = file_sha(classification_path)
    if cls_sha != old["classification_sha256"]:
        raise ValueError("Published metadata differs from M0/M1")
    used = [r for k in ("dev_train", "dev_cal", "test_heldout") for r in old[k]]
    if len(used) != 549 or len({r["variant_id"] for r in used}) != 549 or any(r["suite"] != SUITE for r in used):
        raise ValueError("Unexpected M0/M1 split identity or suite")
    clean = [r for r in used if r["perturbation_type"] == "clean"]
    if len(clean) != 10:
        raise ValueError("Expected all ten original tasks")
    dev, previous_clean, counts = old_development(old, used)
    pool, aliases = published_remaining(classification, used, [r["base_task"] for r in clean])
    remaining_counts = dict(Counter(r["perturbation_type"] for r in pool))
    for source, quota in QUOTAS.items():
        chosen, pool = stratified_take(pool, quota, source)
        dev[source] = [decorate(r, source) for r in chosen]
    clean_sealed, reset_info = freeze_clean(clean, previous_clean)
    dev["test_sealed"].extend(clean_sealed)
    overflow = sorted((r for r in pool if r["perturbation_type"] in {"camera", "layout"}),
                      key=lambda r: rank("overflow-order", r["variant_id"]))
    dev["dev_overflow"] = [decorate(r, "dev_overflow") for r in overflow]
    doc = {"version": 2, "seed": SEED, "suite": SUITE, "strata": ["base_task", "perturbation_type"],
           "split_algorithm": "Proportional largest remainder within each family; SHA-256 rank for selection, ties, and overflow.",
           "sha256_encoding": "Compact sorted-key UTF-8 JSON. manifest_sha256 excludes only its own key.",
           "old_splits_sha256": file_sha(path), "classification_sha256": cls_sha,
           "remaining_counts": remaining_counts, "physical_aliases_excluded": aliases,
           "legacy_episode_metadata_counts": counts, "clean_reset_audit": reset_info, **dev}
    doc["counts"] = {k: dict(Counter(r["perturbation_type"] for r in doc[k])) for k in (*SOURCES, "test_sealed")}
    doc["split_sha256"] = {k: digest(doc[k]) for k in (*SOURCES, "test_sealed")}
    doc["test_sealed_sha256"] = doc["split_sha256"]["test_sealed"]
    doc["manifest_sha256"] = digest(doc)
    validate(doc)
    return doc


def validate(doc):
    if doc["suite"] != SUITE or doc["manifest_sha256"] != digest({k:v for k,v in doc.items() if k != "manifest_sha256"}):
        raise ValueError("Split manifest digest or suite mismatch")
    for source in (*SOURCES, "test_sealed"):
        rows = doc[source]
        if doc["split_sha256"][source] != digest(rows):
            raise ValueError(f"{source} digest mismatch")
        for r in rows:
            if (r["variant_id"] != f'{SUITE}/{r["name"]}' or r["suite"] != SUITE or
                    r["source_split"] != source or type(r["init_index"]) is not int or
                    r["init_state_id"] != r["init_index"]):
                raise ValueError(f"Invalid identity in {source}")
    if (doc["test_sealed_sha256"] != digest(doc["test_sealed"]) or
            Counter(r["perturbation_type"] for r in doc["test_sealed"]) != {**QUOTAS["test_sealed"], "clean": 30} or
            Counter(r["perturbation_type"] for r in doc["dev_extra"]) != QUOTAS["dev_extra"]):
        raise ValueError("Invalid sealed inventory or development quota")
    if set(r["perturbation_type"] for r in doc["dev_overflow"]) - {"camera", "layout"}:
        raise ValueError("Ineligible overflow family")
    if len({r["instance_id"] for r in doc["test_sealed"]}) != 290:
        raise ValueError("Duplicate sealed instance")
    blocked_ids, blocked_pairs = sealed_keys(doc)
    if any(r["variant_id"] in blocked_ids or (r["variant_id"], r["init_index"]) in blocked_pairs
           for source in SOURCES for r in doc[source]):
        raise ValueError("Sealed instance has entered a development pool")
    all_ids = [r["id"] for source in SOURCES for r in doc[source]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Repeated development episode ID")


def sealed_keys(manifest):
    return ({r["variant_id"] for r in manifest["test_sealed"] if r["perturbation_type"] != "clean"},
            {(r["variant_id"], r["init_index"]) for r in manifest["test_sealed"] if r["perturbation_type"] == "clean"})


@lru_cache(maxsize=1)
def load_manifest():
    doc = read_json(OUT)
    validate(doc)
    return doc


def dev_episodes(source_split, manifest=None):
    if source_split not in SOURCES:
        raise ValueError(f"Source unavailable for development: {source_split}")
    doc = load_manifest() if manifest is None else manifest
    return [r.copy() for r in doc[source_split]]


def assert_dev_episode(row, manifest=None):
    doc = load_manifest() if manifest is None else manifest
    blocked_ids, blocked_pairs = sealed_keys(doc)
    identity = (row["variant_id"], row["init_index"])
    if row["variant_id"] in blocked_ids or identity in blocked_pairs:
        raise PermissionError("Requested reset belongs to the sealed set")
    source = row.get("source_split")
    if source not in SOURCES or type(row["init_index"]) is not int or type(row["seed"]) is not int:
        raise ValueError("Unregistered development source or malformed reset")
    if not any(all(candidate[k] == row.get(k) for k in IDENTITY) for candidate in doc[source]):
        raise ValueError(f"Unregistered episode or changed physical reset in {source}")


def publish(doc):
    # Atomic create-only publication keeps a frozen split stable across restarts and races.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=OUT.parent, delete=False) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(handle.name, OUT)
        except FileExistsError:
            if OUT.read_bytes() != data:
                raise RuntimeError(f"Refusing to replace a previously frozen split: {OUT}") from None
    finally:
        Path(handle.name).unlink()


if __name__ == "__main__":
    manifest = build()
    publish(manifest)
    print(json.dumps({"counts": manifest["counts"], "manifest_sha256": manifest["manifest_sha256"],
                      "test_sealed_sha256": manifest["test_sealed_sha256"]}, indent=2))

