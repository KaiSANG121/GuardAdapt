"""Metadata-only registration and fail-closed Phase 3 entry points."""
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path("/home/dky/RoboDojo")
OUTPUTS = ROOT / "outputs"
V3 = OUTPUTS / "guard_adapt_v3"
B2 = V3 / "phase2b_baselines"
OUT = V3 / "phase3_sealed"
CODE = ROOT / "guard_adapt/v3/phase3"
SPLIT = OUTPUTS / "p2c_gate_a/phase0/splits_v2.json"
MANIFESTS = V3 / "sealed_manifests"
SOURCE = "9042ba08131aa9450c0fdb897e914bebb90139e22f790792a2993a0eefd7b5f5"
CONFIG = "20b8e1b34dbf6bc12382b2e0b42fd01d619530523c40d3332c68ed35b38ccd59"
HASHES = {SPLIT: "e492920d8e740c39616aabf048e36be0614c5027151f356ef57be28a191dd30c",
          MANIFESTS/"noise_sealed.json": "462a4476a9b737e834acd79ada68b37b3734c1ff0c759ade9b3ada02c99a78e8",
          MANIFESTS/"sanity_sealed.json": "f8d40a6390b263842673a7c55e56a294710ff2fd6a97a59d6dffe6c6de0bb82e"}
STUB = "954af1cf45ab82657347f8155fb26eef2ed6996e4a9dda915f9f83186a314cc4"

def read(path):
    return json.loads(path.read_bytes())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def rank(prefix, *fields):
    return sha("|".join([prefix, *map(str, fields)]).encode())

def encoded(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()

def write(path, data, *, once=False):
    if not isinstance(data, bytes):
        data = encoded(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free - len(data) - 65536 <= 150e9:
        raise OSError("150 GB reserve")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".stage-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            if once:
                os.fchmod(f.fileno(), 0o444)
            os.fsync(f.fileno())
            if once:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    if path.read_bytes() != data:
                        raise RuntimeError(f"Conflicting immutable registration: {path}")
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def fingerprints():
    m = read(B2/"phase2b_metrics.json")
    assert m["phase3_ready"] is True and m["status"] == "PASS"
    actual = {p: sha((ROOT/p).read_bytes()) for p in m["code_sha256"]}
    assert actual == m["code_sha256"]
    assert sha(json.dumps(actual, sort_keys=True).encode()) == m["code_manifest_sha256"] == SOURCE
    assert sha(json.dumps(m["config"], sort_keys=True).encode()) == m["config_sha256"] == CONFIG
    for p, expected in HASHES.items():
        assert sha(p.read_bytes()) == expected, p
    bridge = sha((B2/"bridge_pca.npz").read_bytes())
    assert bridge == m["config"]["bridge"]["basis_sha256"]
    return dict(phase2b_status="PASS", phase3_ready=True, source=SOURCE, config=CONFIG,
                manifests={p.name:v for p,v in HASHES.items()}, bridge=bridge,
                phase2b_metrics_sha256=sha((B2/"phase2b_metrics.json").read_bytes()))

def key(r):
    i = r["init_index"]
    if type(i) is not int or not 0 <= i < 50:
        raise LeakageError("Invalid initial state")
    return r["variant_id"], i

def entry(r, i, kind):
    name, task = r["name"], r["base_task"]
    assert r["variant_id"] == "libero_10/"+name
    shift = "clean" if kind == "clean" else name[len(task)+1:]
    if kind == "noise":
        shift = "noise_"+name.rsplit("_",1)[1]
    seed = int(rank("GuardAdapt-Phase3-Episode-v1",r["variant_id"],i)[:8],16) % (2**31-1)
    return dict(name=name,task=task,base_task=task,suite="libero_10",variant_id=r["variant_id"],
                init_index=i,seed=seed,shift_id=shift,perturbation_type=kind)

def historical():
    files = [OUTPUTS/k for k in ("guard_adapt_gate0/step1_episodes.jsonl","guard_adapt_gate0/selected_shifts.json",
             "guard_adapt_gate0/pilot/schedules.json","guard_adapt_diag/schedules.json","guard_adapt_diag_e/schedules_e.json",
             "libero_m0_m1_probe/splits.json","libero_m0_m1_probe/screening/supplement_1.json","libero_m0_m1_probe/screening/screen_summary.json")]
    files += [V3/"overnight_p1_p2a"/k/"schedule.json" for k in ("initial_states","sanity","transfer")]
    split = read(SPLIT)
    dev = {r["variant_id"] for k in ("dev_cal","dev_extra","dev_overflow","old_test_heldout") for r in split[k]}
    import re
    for p in files:
        dev.update("libero_10/"+n.decode() for n in re.findall(rb'"(?:libero_10/)?([A-Za-z0-9_-]+)"',p.read_bytes()))
    return dev,{str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in files}

def build():
    locks = fingerprints()
    split = read(SPLIT)
    original = [entry(r,r["init_index"],r["perturbation_type"]) for r in split["test_sealed"]]
    clean = [r for r in original if r["perturbation_type"]=="clean"]
    assert len(clean)==30 and set(Counter(r["task"] for r in clean).values())=={3}
    families = {"Sensor Noise":"noise","Light Conditions":"light","Background Textures":"background"}
    groups = {}
    camera = [r for r in split["test_sealed"] if r["perturbation_type"]=="camera" and r["published_difficulty"]==5]
    assert len(camera)==len({r["variant_id"] for r in camera})==59
    tasks=set()
    for r in sorted(camera,key=lambda r:rank("GuardAdapt-Phase3-Camera-v1",r["variant_id"])):
        if r["base_task"] in tasks or len(tasks)==5:
            continue
        tasks.add(r["base_task"])
        assert r["init_index"]==0
        groups[r["variant_id"]]=("camera",[r])
    original_count = len(original)
    for name in ("noise","sanity"):
        for r in read(MANIFESTS/(name+"_sealed.json"))["rows"]:
            kind=families[r["category"]]
            groups.setdefault(r["variant_id"],(kind,[]))[1].append(r)
            original.append(entry(r,r["init_index"],kind))
    extra,folds=[],{}
    for v,(kind,rows) in groups.items():
        r=rows[0]
        clean_ids={c["init_index"] for c in clean if c["task"]==r["base_task"]}
        held=[x["init_index"] for x in rows]
        pool=set(range(50))-clean_ids-set(held)
        if kind=="camera":
            additions=sorted(pool,key=lambda i:rank("GuardAdapt-Phase3-CamHoldout-v1",v,i))[:15]
            held+=additions
            extra.extend(entry(r,i,kind) for i in additions)
        pool-=set(held)
        size=15 if kind in ("light","background") else 30
        order=sorted(pool) if size==15 else sorted(pool,key=lambda i:rank("GuardAdapt-Phase3-Stream-v1",v,i))
        folds[v]=dict(kind=kind,main=[entry(r,i,kind) for i in held],stream=[entry(r,i,kind) for i in order[:size]])
        assert not clean_ids.intersection(held) and len(set(held))==(15 if size==15 else 16)
    dev,history=historical()
    assert not set(folds)&dev, set(folds)&dev
    assert original_count==290 and len(original)==430 and len(extra)==75 and len(folds)==14
    p=dict(version="GuardAdapt v3.1 Phase 3",locks=locks,history_sha256=history,original=original,extra=extra,
           folds=folds,clean=clean,config=read(B2/"phase2b_metrics.json")["config"],
           method_order=["GuardAdapt","FlowDAgger","CleanReplay-12.5%","Arm D","TimelyDAgger"],
           seeds=[0,1,2],baseline_seed=0,targets=[5,10],sanity_seed=0,sanity_cap=5,
           eligibility="exact canonical (variant_id, init_index); all streams exclude the base task's sealed clean indices",
           stream_order="seed 0 uses registered order; other seeds use Phase 2B stream-order permutation",
           pairing="all methods use the same per-instance seed. Exact two-sided McNemar within seed; common seed 0 for method comparisons. Clean tests and Wilson intervals per shift on 30 unique clean instances. Cross-shift clean SR is macro-averaged; repeated clean instances never treated as independent.",
           intervals="Wilson per seed; GuardAdapt reports mean and sample SD across three seeds",
           monitoring="Autonomous holdout, native five-step cadence, strict > cutoff. T_cut is median terminal step of healthy episodes in each stratum; unavailable without healthy episodes. ACI feedback follows successful episodes in immutable manifest order. Elapsed-Time full/capped terminal-time AUROC follows Phase 2. For causal alarm metrics use dev_cal healthy elapsed times and the locked alpha=0.15 conformal rule; never fit on sealed outcomes.",
           resource="simulated rescue proxy; single resident pi05; BF16 LoRA archives; >150 decimal GB free",
           exhaustion="score the final actual_k model even if below target; identical checkpoints reuse exact paired evidence")
    Phase3Seal(p)
    return p

class LeakageError(RuntimeError):
    pass

class Phase3Seal:
    def __init__(self,protocol):
        self.hold={key(r):r for r in protocol["original"]+protocol["extra"]}
        self.stream={key(r):r for f in protocol["folds"].values() for r in f["stream"]}
        self.clean={key(r) for r in protocol["clean"]}
        if len(self.hold)!=505 or len(self.stream)!=360 or self.hold.keys() & self.stream.keys():
            raise LeakageError("Overlapping or incomplete registered cohorts")
        for r in self.stream.values():
            if ("libero_10/"+r["task"],r["init_index"]) in self.clean:
                raise LeakageError("Deployment aliases a sealed clean reset")

    def require(self,row,role):
        k=key(row)
        if role in ("anchor","clean_replay"):
            if k in self.hold or k in self.stream:
                raise LeakageError(f"{role} received Phase 3 data: {k}")
            from guard_adapt.v3.seal_v3 import SealV3
            SealV3.from_disk().assert_open(*k)
            return
        registry={"evaluate":self.hold,"deploy":self.stream,"train":self.stream}
        if role not in registry or registry[role].get(k)!=row:
            raise LeakageError(f"Unauthorized {role}: {k}")
