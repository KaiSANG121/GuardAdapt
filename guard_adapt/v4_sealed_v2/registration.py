"""Deterministic metadata-only cohort matching, frozen before the first rollout."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import json
import re
from .runtime import ROOT,DEV,OUT,V3,read,digest
from guard_adapt.v3.seal_v3 import INDEX,SealV3

TAG="GuardAdapt-v4.2-Sealed-v2-20261127"
LOCK=DEV/"guardadapt_v4_dev_lock.json"
LOCK_SHA="a69328cc4fc079a5e81d1e27b2a94dae2022f2eaf0dd0496778295f7d9731b64"
SPLIT=ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json"
OLD=V3/"phase3_sealed/phase3_protocol.json"
PROTOCOL=OUT/"sealed_v2_protocol.json"
RECEIPT=OUT/"UNSEAL_V2_RECEIPT.json"
ANCHOR_SOURCE=ROOT/"outputs/guard_adapt_gate0/pilot/clean_anchor_source.json"
SLOTS=[("camera",5)]*3+[("noise",4),("noise",4),("noise",5),("light",2),("light",5),("background",2),("background",5)]
CATEGORIES={"camera":"Camera Viewpoints","noise":"Sensor Noise","light":"Light Conditions","background":"Background Textures"}
METHODS=("v3.1","TimelyDAgger-Fair","Elapsed-ArmC","v4.2")


def rank(*parts):
    return hashlib.sha256(json.dumps([TAG,*parts],ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def verify_lock():
    lock=read(LOCK)
    assert digest(LOCK)==LOCK_SHA and (lock["status"],lock["verdict"],lock["sealed_hits"])==("LOCKED","PASS",0)
    assert set(lock["sources"])=={str(p.relative_to(ROOT)) for p in (ROOT/"guard_adapt/v4").rglob("*.py")}
    for field in ("sources","base_implementation_sha256","evidence_sha256"):
        base=DEV if field=="evidence_sha256" else ROOT
        for name,expected in lock[field].items():
            assert digest(base/name)==expected,name
    inv=read(DEV/"v42_inventory.json")
    for name,info in inv["source_sha256"].items():
        assert digest(ROOT/name)==info["sha256"],name
    assert digest(INDEX)==inv["catalog_sha256"]
    anchors=read(ANCHOR_SOURCE)
    assert len(anchors)==100
    seal=SealV3.from_disk()
    for a in anchors:
        seal.assert_open(a["variant_id"],a["init_index"])
    assert seal.sealed_hits==0
    paths=[SPLIT,OLD,INDEX,V3/"sealed_manifests/noise_sealed.json",V3/"sealed_manifests/sanity_sealed.json",
           ANCHOR_SOURCE,ANCHOR_SOURCE.with_name("clean_anchor_pool.pkl.gz"),DEV/"b0_scan_calibration.json",
           DEV/"b0_calibration.json",V3/"phase2b_baselines/bridge_pca.npz",DEV/"v42_inventory.json"]
    receipt=dict(dev_lock_sha256=digest(LOCK),verified={k:len(lock[k]) for k in ("sources","base_implementation_sha256","evidence_sha256")},
                 inputs={str(p.relative_to(ROOT)):digest(p) for p in paths})
    manifest=read(V3/"sealed_manifests/sha256.json")
    for p in (SPLIT,*paths[3:5]):
        assert manifest[p.name]==digest(p)
    assert digest(paths[-2])==lock["monitor_calibration"]["bridge_sha256"]
    return receipt


def metadata_rows(obj):
    if isinstance(obj,dict):
        if "variant_id" in obj and type(obj.get("init_index")) is int:
            yield obj
        else:
            for v in obj.values():yield from metadata_rows(v)
    elif isinstance(obj,list):
        for v in obj:yield from metadata_rows(v)


def camera_pose(name):
    m=re.fullmatch(r"(.+)_view_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_(-?\d+)_initstate_(\d+)",name)
    if m:
        t,a,b,c,d,e,i=m.groups()
        return (t,int(a)%360,int(b)%360,int(c),int(d)%360,int(e)%360,int(i))


def build():
    hashes=verify_lock()
    inv=read(DEV/"v42_inventory.json");split=read(SPLIT);old=read(OLD)
    tasks=sorted({r["base_task"] for r in split["dev_cal"]})
    assert len(tasks)==10
    published={r["name"]:r for r in read(INDEX)["libero_10"]}
    named=set(); historical=defaultdict(set); physical=defaultdict(set)
    for path in inv["source_sha256"]:
        data=(ROOT/path).read_bytes()
        named.update(published.keys() & set(m.decode() for m in re.findall(rb"[A-Za-z0-9_-]+",data)))
        docs=[json.loads(line) for line in data.splitlines() if line] if path.endswith(".jsonl") else [json.loads(data)]
        for obj in docs:
            for r in metadata_rows(obj):
                vid=r["variant_id"];i=r["init_index"];historical[vid].add(i)
                pose=camera_pose(vid.split("/")[-1])
                if pose:physical[pose].add(i)
    clean=sorted(old["clean"],key=lambda r:rank("clean",r["variant_id"],r["init_index"]))
    clean_ids=defaultdict(set)
    for r in clean:clean_ids[r["task"]].add(r["init_index"])
    assert set(clean_ids)==set(tasks) and all(len(ix)==3 for ix in clean_ids.values())
    assert {(r["variant_id"],r["init_index"]) for r in clean}=={(r["variant_id"],r["init_index"]) for r in split["test_sealed"] if r["perturbation_type"]=="clean"}
    camera_names={r["name"] for r in split["test_sealed"] if r["perturbation_type"]=="camera" and r["published_difficulty"]==5 and r["variant_id"] not in old["folds"]}
    assert len(camera_names)==54
    candidates={}
    for kind,level in set(SLOTS):
        rs=[]
        for name,r in published.items():
            if r["category"]!=CATEGORIES[kind] or r["difficulty_level"]!=level:continue
            if (name not in camera_names) if kind=="camera" else (name in named):continue
            t,=(t for t in tasks if name.startswith(t+"_"))
            rs.append((name,t))
        candidates[(kind,level)]=rs
    for kind,count in (("noise",140),("light",226),("background",239)):
        found=sum(1 for n,r in published.items() if r["category"]==CATEGORIES[kind] and (kind!="noise" or r["difficulty_level"] in (4,5)) and n not in named)
        assert found==inv["rows"][CATEGORIES[kind]]["count"]==count
    @lru_cache(None)
    def solve(slot,taken):
        if slot==len(SLOTS):return ()
        for name,t in sorted(candidates[SLOTS[slot]],key=lambda rec:rank("fold",slot,rec[0])):
            if t in taken:continue
            rest=solve(slot+1,taken|{t})
            if rest is not None:return ((name,t),*rest)
        return None
    chosen=solve(0,frozenset())
    if chosen is None:raise RuntimeError("No deterministic matching of all ten task and difficulty slots")
    folds={}
    for slot,((name,t),(kind,level)) in enumerate(zip(chosen,SLOTS,strict=True)):
        vid="libero_10/"+name
        blocked=set(clean_ids[t]) | historical[vid]
        if kind=="camera":blocked|={0}|physical[camera_pose(name)]
        indices=sorted(set(range(50))-blocked,key=lambda i:rank("init",vid,i))
        assert len(indices)>=(46 if kind=="camera" else 47)
        low=kind in ("light","background")
        n,m=(15,15) if low else (20,25)
        def entry(i):
            shift=name[len(t)+1:]
            if kind=="noise":shift="noise_"+name.rsplit("_",1)[1]
            return dict(task=t,base_task=t,suite="libero_10",name=name,variant_id=vid,init_index=i,
                        seed=int(rank("policy-seed",vid,i)[:8],16)&0x7fffffff,perturbation_type=kind,
                        difficulty_level=level,shift_id=shift)
        group=("sanity_" if low else "")+f"{kind}_{slot+1:02d}"
        folds[group]=dict(kind=kind,level=level,task=t,variant_id=vid,excluded_indices=sorted(blocked),
                          main=[entry(i) for i in indices[:n]],stream=[entry(i) for i in indices[n:n+m]])
    return dict(version="Sealed-v2",tag=TAG,slots=SLOTS,fold_order=list(folds),folds=folds,clean=clean,hashes=hashes,
                identity="准入单位为 (variant_id, init_index)。LIBERO-plus 每个基础任务的 50 个 .pruned_init 物理初态由不同视觉变体共享。新颖性针对该变体与初态的组合。三个相机折另排除旧 v1 使用的索引 0。所有偏移折均排除本任务的三个封存 Clean 索引，main 与 stream 的初态互斥。共享 Clean 面板沿用 v1 的 30 个封存实例。",
                matching="First feasible lexicographic tuple by SHA256 of compact JSON [tag,fold,slot,name]. Per-variant index order uses [tag,init,variant_id,i].",
                methods=["Base",*METHODS],main_seeds=[0,1,2],sanity_seeds=[0],targets=[5,10],sanity_cap=5,
                safety_protocol="All 15 safety deployments are billed even after the fifth update. At the cap freeze weights, continue end-of-episode feedback, and shadow every call at pre-update weights.",
                statistics="Report each seed, mean and sample SD; Wilson intervals and paired two-sided McNemar within seed. Repeated instances across seeds/clean panels are not independent. Identify same-attained-budget pairs and count all rescue costs.",
                calibration="Read frozen Dev parameters, PCA and references; no fitting or outcome-based roster changes.")
