"""Freeze metadata-only manifests; reject every prohibited instance before opening payloads."""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import time
from functools import lru_cache
from numbers import Integral
from pathlib import Path

from guard_adapt.seal import Seal
from guard_adapt.v3.inventory_v3 import ROOT, OUT, V3, write

SPLIT = ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json"
INDEX = ROOT/"libero_probe/vendor/LIBERO-plus/libero/libero/benchmark/task_classification.json"
MANIFESTS = V3 / "sealed_manifests"
FILES = ("noise_sealed.json", "sanity_sealed.json")
TAG = "GuardAdapt v3.1 20261122"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rank(*parts):
    return sha(json.dumps([TAG, *parts], ensure_ascii=False, separators=(",",":")).encode())

def historical_metadata():
    """The three visual diagnostic pipelines enumerate every eligible rollout in these rosters.
    Original probe and P2C rosters additionally cover clean, layout, init and camera experiments.
    Exclude all identifiers found, including planned but unexecuted variants.
    """
    listings = ("guard_adapt_gate0/step1_episodes.jsonl","guard_adapt_gate0/selected_shifts.json",
                "guard_adapt_gate0/pilot/schedules.json","guard_adapt_diag/schedules.json",
                "guard_adapt_diag_e/schedules_e.json","p2c_gate_a/phase0/splits_v2.json",
                "libero_m0_m1_probe/splits.json","libero_m0_m1_probe/screening/supplement_1.json",
                "libero_m0_m1_probe/screening/screen_summary.json")
    names, provenance = set(), {}
    for rel in listings:
        data = (ROOT/"outputs"/rel).read_bytes()
        names.update(s.decode() for s in re.findall(rb'"(?:libero_10/)?([A-Za-z0-9_-]+)"', data))
        provenance[rel] = sha(data)
    return names, provenance

def write_once(path, obj):
    if path.exists():
        if json.loads(path.read_bytes()) != obj:
            raise RuntimeError(f"Locked manifest differs at {path}")
    else:
        write(path,obj)
        path.chmod(0o444)

def initialize():
    MANIFESTS.mkdir(parents=True,exist_ok=True)
    with (MANIFESTS/"manifest.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (MANIFESTS/"sha256.json").exists():
            return SealV3.from_disk()
        split = json.loads(SPLIT.read_bytes())
        prior = Seal(split)
        published = json.loads(INDEX.read_bytes())["libero_10"]
        reserved, evidence = historical_metadata()
        candidates = [r for r in published if r["name"] not in reserved]
        used_tasks = set()
        def select(kind, slot, quota, predicate):
            rows = [r for r in candidates if r["category"]==kind and predicate(r["name"])]
            def base(r):
                return re.split(r"_view_|_(?:light|table|tb)_",r["name"],maxsplit=1)[0]
            pick=min(rows,key=lambda r:(base(r) in used_tasks, abs(r["difficulty_level"]-(1+slot%5)),rank("pick",kind,slot,r["name"])))
            task=base(pick)
            used_tasks.add(task)
            variant="libero_10/"+pick["name"]
            assert variant not in prior.sealed_nonclean_variants
            ids=sorted((i for i in range(50) if ("libero_10/"+task,i) not in prior.sealed_clean_pairs),key=lambda i:rank("reset",variant,i))[:quota]
            assert len(ids)==quota
            return [dict(variant_id=variant,name=pick["name"],base_task=task,suite="libero_10",category=kind,
                         classification_id=pick["id"],published_difficulty=pick["difficulty_level"],init_index=i,
                         instance_id=f"{variant}#init={i}") for i in ids]
        noise, sanity = [], []
        for slot in range(5):
            noise += select("Sensor Noise",slot,16,lambda name:(int(name.rsplit("_",1)[1])-1)//10==slot)
        for k in ("Light Conditions","Background Textures"):
            for slot in (1,4):
                # Distinct variants and tasks in each stratum.
                part=select(k,slot,15,lambda name:all(r["name"]!=name for r in sanity))
                sanity+=part
        for fname, rows in zip(FILES,[noise,sanity]):
            write_once(MANIFESTS/fname, dict(protocol=TAG, rows=rows,
                scope="whole published variants reserved, including every listed init",historical_rosters_sha256=evidence,
                classification_sha256=sha(INDEX.read_bytes()), splits_v2_sha256=sha(SPLIT.read_bytes())))
        write_once(MANIFESTS/"sha256.json", {f:sha((MANIFESTS/f).read_bytes()) for f in FILES} | {"splits_v2.json":sha(SPLIT.read_bytes())})
    return SealV3.from_disk()

class SealedAccess(AssertionError):
    pass

class SealV3(Seal):
    def __init__(self, test=False):
        hashes=json.loads((MANIFESTS/"sha256.json").read_bytes())
        self.manifest_rows={}
        data=SPLIT.read_bytes()
        if sha(data)!=hashes["splits_v2.json"]:
            raise ValueError("Historical split SHA256 mismatch")
        historical=json.loads(data)
        super().__init__(historical)
        self.manifest_rows["test_sealed"]=historical["test_sealed"]
        extra=set()
        for name,n in zip(FILES,(80,60)):
            data=(MANIFESTS/name).read_bytes()
            if sha(data)!=hashes[name]:
                raise ValueError(f"{name} SHA256 mismatch")
            rows=json.loads(data)["rows"]
            assert len({r["instance_id"] for r in rows})==len(rows)==n
            groups={r["variant_id"] for r in rows}
            assert groups.isdisjoint(extra | self.sealed_nonclean_variants)
            extra.update(groups)
            self.manifest_rows[name[:-5]]=rows
        self.sealed_nonclean_variants=frozenset(extra | self.sealed_nonclean_variants)
        self.sealed_instance_ids=frozenset(r["instance_id"] for rows in self.manifest_rows.values() for r in rows)
        self.test=test
        self.rejections=0

    @classmethod
    @lru_cache(maxsize=1)
    def from_disk(cls):
        return cls()

    @classmethod
    def for_test(cls):
        return cls(test=True)

    @property
    def sealed_hits(self):
        if self.test:
            return self.rejections
        p=OUT/"seal_denials.jsonl"
        return len(p.read_bytes().splitlines()) if p.exists() else 0

    def assert_open(self, variant, initial_state, seed=None):
        if not isinstance(variant,str) or not re.fullmatch(r"libero_10/[A-Za-z0-9_-]+",variant):
            raise ValueError("Invalid canonical variant_id")
        if isinstance(initial_state,bool) or not isinstance(initial_state,Integral) or not 0<=initial_state<50:
            raise ValueError("Invalid initialization")
        if variant in self.sealed_nonclean_variants or (variant,initial_state) in self.sealed_clean_pairs:
            self.rejections+=1
            if not self.test:
                with (OUT/"seal_denials.jsonl").open("a") as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    f.write(json.dumps(dict(epoch=time.time(),pid=os.getpid(),variant=variant,init_index=int(initial_state)))+"\n")
                    f.flush()
                    os.fsync(f.fileno())
            raise SealedAccess(f"Sealed instance: {variant}#{initial_state}")

    def check(self,row):
        self.assert_open(row["variant_id"],row["init_index"])
        super().check(row)

def install():
    import guard_adapt.seal as legacy
    import sys
    legacy.load_seal=SealV3.from_disk
    for name,mod in list(sys.modules.items()):
        if name.startswith("guard_adapt.") and hasattr(mod,"load_seal"):
            mod.load_seal=SealV3.from_disk
    return SealV3.from_disk()

if __name__=="__main__":
    seal=initialize()
    print({k:len(v) for k,v in seal.manifest_rows.items()},flush=True)
