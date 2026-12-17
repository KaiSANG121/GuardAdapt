"""Static variant inventory. Read only catalog and identified historical rosters."""
import hashlib
import re
from collections import Counter

from .runtime import ROOT, V3, OUT, PROTOCOL, configure, read, write
from guard_adapt.v3.seal_v3 import INDEX

LISTS = (
    "libero_m0_m1_probe/splits.json", "libero_m0_m1_probe/screening/supplement_1.json",
    "libero_m0_m1_probe/screening/screen_summary.json", "guard_adapt_gate0/step1_episodes.jsonl",
    "guard_adapt_gate0/selected_shifts.json", "guard_adapt_gate0/pilot/schedules.json",
    "guard_adapt_gate0/pilot/clean_anchor_source.json", "guard_adapt_diag/schedules.json",
    "guard_adapt_diag_e/schedules_e.json", "p2c_gate_a/phase0/splits_v2.json",
    "guard_adapt_v3/overnight_p1_p2a/initial_states/schedule.json",
    "guard_adapt_v3/overnight_p1_p2a/transfer/schedule.json",
    "guard_adapt_v3/overnight_p1_p2a/sanity/schedule.json",
    "guard_adapt_v3/sealed_manifests/noise_sealed.json","guard_adapt_v3/sealed_manifests/sanity_sealed.json",
)

def main(receipt="inventory.json"):
    guard = configure()
    catalog = read(INDEX)["libero_10"]
    split = read(ROOT/"outputs/p2c_gate_a/phase0/splits_v2.json")
    tasks = {r["base_task"] for r in split["dev_cal"]}
    assert len(tasks)==10
    names = {r["name"] for r in catalog}
    prior, provenance = set(), {}
    for path in [ROOT/"outputs"/f for f in LISTS]+[PROTOCOL]:
        data = path.read_bytes()
        words = set(re.findall(rb"[A-Za-z0-9_-]+", data))
        observed = names.intersection(w.decode("ascii") for w in words)
        prior.update(observed)
        provenance[str(path.relative_to(ROOT))] = dict(sha256=hashlib.sha256(data).hexdigest(),published_variants=len(observed),camera_d5=sum(r["name"] in observed and r["category"]=="Camera Viewpoints" and r["difficulty_level"]==5 for r in catalog))
    # Also exclude alternative published spellings of the same normalized camera pose.
    def physical(n):
        base,view = n.split("_view_",1)
        pose, idx = view.split("_initstate_")
        yaw,el,dist,wy,we = map(int,pose.split("_"))
        return base,yaw%360,el%360,dist,wy%360,we%360,int(idx)
    poses = {physical(n) for n in prior if re.search(r"_view_[0-9_-]+_initstate_[0-9]+$",n)}
    rows = {}
    for category,levels in (("Camera Viewpoints",{5}),("Sensor Noise",{4,5}),("Light Conditions",None),("Background Textures",None)):
        counts = Counter()
        difficulties = Counter()
        level_tasks = {}
        used = set()
        for r in catalog:
            n = r["name"]
            if r["category"]!=category or levels and r["difficulty_level"] not in levels or n in prior:
                continue
            if category=="Camera Viewpoints" and physical(n) in poses:
                continue
            base, = (t for t in tasks if n.startswith(t+"_"))
            counts[base]+=1
            difficulties[r["difficulty_level"]]+=1
            level_tasks.setdefault(r["difficulty_level"],set()).add(base)
            used.add(n)
        assert len(used)==sum(counts.values()) and used.isdisjoint(prior)
        published=[r for r in catalog if r["category"]==category and (not levels or r["difficulty_level"] in levels)]
        rows[category]=dict(published=len(published),excluded_by_name=sum(r["name"] in prior for r in published),excluded_by_pose=sum(r["name"] not in prior for r in published)-len(used),count=len(used),base_tasks=len(counts),by_task=dict(counts),by_difficulty=dict(difficulties),base_tasks_by_difficulty={k:len(v) for k,v in level_tasks.items()})
    protocol = read(PROTOCOL)
    camera_folds = {variant for variant, fold in protocol["folds"].items() if fold["kind"] == "camera"}
    d5 = {r["variant_id"]:r["base_task"] for r in split["test_sealed"]
          if r["perturbation_type"] == "camera" and r["published_difficulty"] == 5}
    assert camera_folds <= d5.keys()
    d5_remaining = {variant:task for variant,task in d5.items() if variant not in camera_folds}
    evaluated = {r["variant_id"] for key in ("original","extra","clean") for r in protocol[key]}
    for fold in protocol["folds"].values():
        evaluated.update(r["variant_id"] for key in ("main","stream") for r in fold[key])
    outside_all = {variant:task for variant,task in d5.items() if variant not in evaluated}
    d4_remaining = {r["name"]:next(t for t in tasks if r["name"].startswith(t+"_")) for r in catalog
                    if r["category"] == "Camera Viewpoints" and r["difficulty_level"] == 4 and r["name"] not in prior}
    def counts(pool):
        by_task = Counter(pool.values())
        return dict(count=len(pool), base_tasks=len(by_task), by_task=dict(by_task))
    supplemental = dict(camera_d5_outside_all_evaluation_rosters=counts(outside_all),
                        camera_d5_outside_phase3_camera_folds=counts(d5_remaining),
                        camera_d4_absent_from_historical_manifests=counts(d4_remaining),
                        d5_variants_named=len(d5), d5_protocol_camera_folds=len(camera_folds),
                        scope="Static protocol original+extra frozen Base evaluation, clean, main and stream rosters; separate camera adaptation fold count. Historical manifest names for D4. No run-level execution or outcome records opened.")
    out=dict(supplemental=supplemental,rows=rows,source_sha256=provenance,catalog_sha256=hashlib.sha256(INDEX.read_bytes()).hexdigest(),
             excluded_named_variants=len(prior),sealed_hits=guard.sealed_hits)
    write(OUT/receipt,out)
    print({k:(v["count"],v["base_tasks"]) for k,v in rows.items()})

if __name__ == "__main__":
    main()
