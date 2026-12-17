"""Immutable paired evaluation schedules, deterministic policy seeds, and crash-safe artifacts."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

from guard_adapt.env_loader import catalog, make_instance
from guard_adapt.seal import load_seal


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], "big")


def ident(row):
    return row["variant_id"] + "#init=" + str(row["init_index"])


def rounds(groups):
    for i in range(max(map(len, groups))):
        for group in groups:
            if i < len(group):
                yield group[i]


def schedules(groups):
    seal = load_seal()
    clean = sorted((e for e in catalog() if e["perturbation_type"] == "clean"),key=lambda e:e["task"])
    assert len(clean) == 10

    def instances(e, indices, cohort):
        clean_variant = "libero_10/" + e["task"]
        return [make_instance(e, j, seed(cohort, e["variant_id"], j))
                for j in indices if (clean_variant, j) not in seal.sealed_clean_pairs]

    retention = [r for e in clean for r in instances(e, range(49,19,-1),"retention")[:2]]
    reserved = {(r["task"],r["init_index"]) for r in retention}
    assert len(reserved) == 20
    out = {}
    for g in groups:
        gid = g["shift_id"]
        entries = sorted(g["entries"], key=lambda e:seed(gid,e["task"]))
        assert len({e["task"] for e in entries}) == len(entries)
        if g["category"] == "camera":
            train_tasks, bonus_tasks = entries,[]
        else:
            # Unscreened tasks with the same shift may contribute only to transfer.
            available = {e["task"]:e for e in g.get("bonus_entries", [])
                         if e["task"] not in {v["task"] for v in entries}}
            extra = sorted(available.values(),key=lambda e:seed(gid,e["task"]))
            assert all(e["shift_id"] == entries[0]["shift_id"] for e in extra)
            split = max(1,min(len(entries),len(entries)+len(extra)-5))
            train_tasks, bonus_tasks = entries[:split], (extra+entries[split:])[:5]
        screened = {(r["variant_id"],r["init_index"]) for r in g["screen_instances"]}
        def eligible(e):
            return [i for i in range(4,50) if (e["task"],i) not in reserved
                    and (e["variant_id"],i) not in screened]
        def new_eval(e):
            return instances(e,[i for i in eligible(e) if i >= 20],"holdout")
        main = list(rounds([new_eval(e) for e in train_tasks]))[:10]
        bonus = list(rounds([new_eval(e) for e in bonus_tasks]))[:max(5,len(bonus_tasks))] if bonus_tasks else []
        main_pairs={(r["task"],r["init_index"]) for r in main}
        def train(e):
            indices = [i for i in eligible(e) if (e["task"],i) not in main_pairs]
            indices.sort(key=lambda j:seed("training",gid,e["task"],j))
            return instances(e,indices,"deployment")
        stream = list(rounds([train(e) for e in train_tasks]))
        seen = {ident(r) for r in main+bonus+stream+retention}
        assert len(main)==10 and len(seen)==len(main+bonus+stream+retention)
        assert not ({r["task"] for r in stream} & {r["task"] for r in bonus})
        assert not ({(r["variant_id"],r["init_index"]) for r in main+bonus+stream}
                    & {(r["variant_id"],r["init_index"]) for r in g["screen_instances"]})
        out[gid]={"main":main,"clean":retention,"bonus":bonus,"stream":stream}
    return out


@contextmanager
def atomic(path,mode="wb"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,mode=mode,delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)


def json_file(path, data):
    with atomic(path,"w") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def lines(path):
    path = Path(path)
    if not path.exists():
        return []
    result = []
    # A torn final append is recoverable. A malformed committed record is an error.
    with path.open("rb+") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(pos)
                break
            result.append(json.loads(line))
    return result


def append(path,row):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":")) + "\n"
    with path.open("a") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


def dump(path,obj,compress=False):
    with atomic(path) as f:
        if compress:
            with gzip.GzipFile(fileobj=f,mode="wb",compresslevel=1) as z:
                pickle.dump(obj,z,protocol=5)
        else:
            pickle.dump(obj,f,protocol=5)


def read(path,compress=False):
    with (gzip.open if compress else open)(path,"rb") as f:
        return pickle.load(f)

