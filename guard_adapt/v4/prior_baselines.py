"""Reuse an archived multi-seed Arm C comparison only after exact roster and ledger checks."""
import numpy as np
from .runtime import OUT,V3,configure,read
from .adaptation import bill
from .stream import immutable,hashfile
from guard_adapt.v3.monitor_v3 import mcnemar
from statistics import mean


def lookup(group,seed_id,fold,base):
    if not seed_id or group.startswith("sanity_"):
        return None
    from guard_adapt.pilot_data import seed,ident
    guard=configure()
    for cohort in ("stream","main","clean"):
        for row in fold[cohort]:
            guard.check(row)
            guard.assert_open("libero_10/"+row["task"],row["init_index"])
    source=V3/"phase2b_baselines/cells/b4"/group/f"seed-{seed_id}"
    if not (source/"protocol.json").is_file():
        return None
    plan=read(source/"protocol.json")
    roster=[fold["stream"][i] for i in np.random.default_rng(seed("stream-order",group,seed_id)).permutation(len(fold["stream"]))]
    assert plan["roster"]==roster and plan["main"]==fold["main"] and plan["clean"]==fold["clean"]
    assert plan["recipe"]==1 and plan["arm"]=="C" and plan["block"]=="b4" and plan["targets"]==[5,10]
    assert plan["init_seed"]==seed("diag-init","C",f"{group}/stream_seed={seed_id}")
    cells={}
    for k in (5,10):
        path=source/f"k{k}/cell.json"
        if not path.is_file():
            return None
        old=read(path)
        if old.get("status")!="PASS":
            return None
        assert old["sealed_hits"]==0 and old.get("actual_k",old["k"])==k and old["stream_seed"]==seed_id
        ledger=[read(source/f"stream-{i:03d}.json") for i in range(old["n_stream"])]
        assert all(r["instance"]==row and r["sealed_hits"]==0 for r,row in zip(ledger,roster[:len(ledger)],strict=True))
        costs=bill(ledger)
        assert costs["calls"]==old["human_calls"] and costs["human_steps"]==old["human_steps"]
        called=[r for r in ledger if r["called"]]
        assert sum(r["effective_update"] for r in ledger)==k
        cohorts={}
        for side in ("main","clean"):
            rr=old[side]["episodes"]
            assert [(r["instance_id"],r["seed"]) for r in rr]==[(ident(row),row["seed"]) for row in fold[side]]
            ref=base[side]
            assert [(r["instance_id"],r["seed"]) for r in rr]==[(r["instance_id"],r["seed"]) for r in ref]
            paired=mcnemar([r["success"] for r in ref],[r["success"] for r in rr])
            cohorts[side]=dict(episodes=rr,sr=mean(r["success"] for r in rr),base_sr=mean(r["success"] for r in ref),vs_base=paired)
        gain=cohorts["main"]["vs_base"]["gained"]-cohorts["main"]["vs_base"]["lost"]
        cells[str(k)]=dict(group=group,seed=seed_id,method="dd_ratio60-dynamic",target=k,actual_k=k,
                           status="PASS",bill=costs,net_ood_episodes=gain,rohe=gain/costs["human_steps"],
                           mean_first_alarm=mean(r["first_alarm"] for r in called),mean_rescue_steps=costs["human_steps"]/len(called),
                           success_given_call=mean(r["success"] for r in called),calls_per_deployment=len(called)/len(ledger),
                           cohorts=cohorts,sealed_hits=guard.sealed_hits,archive_source=str(path),source_sha256=hashfile(path))
    return dict(group=group,seed=seed_id,method="dd_ratio60-dynamic",cells=cells,actual_k=10,bill=cells["10"]["bill"],sealed_hits=0)
