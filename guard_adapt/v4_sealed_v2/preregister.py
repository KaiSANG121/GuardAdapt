"""Preflight is metadata only. The explicit unseal subcommand commits the read-only receipt."""
import sys
from .runtime import ROOT,OUT,CODE,isolate,read,write,digest,old_trees
from .registration import build,PROTOCOL,RECEIPT,ANCHOR_SOURCE,LOCK,OLD
from .seal import SealedV2Seal,LeakageError


def leakage(p):
    gate=SealedV2Seal(p); attempts=0
    def deny(*args):
        nonlocal attempts
        attempts+=1
        try:gate.require(*args)
        except LeakageError:return
        raise AssertionError(args)
    for row in gate.hold.values():
        gate.require(row,"evaluate")
        for role,channel,paired in (("evaluate","episode",True),("evaluate","renderer",False),("deploy","episode",True),("deploy","renderer",False),("train","episode",False)):
            deny(row,role,channel,paired)
    for row in gate.stream.values():
        gate.require(row,"deploy",paired=True);gate.require(row,"train")
        deny(row,"evaluate");deny(dict(row,seed=row["seed"]^1),"deploy")
        rend=gate.clean_render[row["task"],row["init_index"],row["seed"]]
        gate.require(rend,"deploy","renderer")
        deny(rend,"evaluate","renderer");deny(rend,"deploy","episode")
    anchors=read(ANCHOR_SOURCE)
    for row in anchors:gate.anchor(row)
    assert gate.sealed_hits==attempts
    return dict(status="PASS",holdout=210,stream=210,anchors=len(anchors),expected_denials=attempts,
                production_denials=0,clean_panel=30,methods=5)


def static():
    isolate()
    p=build()
    old=read(OLD)
    exercised={}
    for i,row in enumerate(old["original"]+old["extra"]):
        if row["perturbation_type"]!="clean" and (OLD.parent/f"frozen/episode-{i:03d}.json").is_file():
            exercised.setdefault(row["task"],set()).add(row["init_index"])
    clean={r["task"]:{a["init_index"] for a in p["clean"] if r["task"]==a["task"]} for r in p["clean"]}
    caps={t:50-len(ids|exercised.get(t,set())) for t,ids in clean.items()}
    write(OUT/"s2_0_static_audit.json",dict(hashes=p["hashes"],task_level_max_fresh_physical_resets=caps,
          historical_frozen_receipts=sum((OLD.parent/f"frozen/episode-{i:03d}.json").is_file() for i in range(len(old["original"]+old["extra"]))),
          slots=[dict(group=g,task=f["task"],kind=f["kind"],difficulty=f["level"],eligible_indices=50-len(f["excluded_indices"])) for g,f in p["folds"].items()],
          scope="Novel shifted instance = (published variant or identical normalized camera pose, init_index). Visual variants share physical reset states within each base task. The shared clean panel reuses 30 named v1 instances."),once=True)
    write(OUT/"s2_0_leakage_tests.json",leakage(p),once=True)
    return p


def transport_test(p):
    import json,os
    from unittest.mock import patch
    from guard_adapt import env_loader
    from . import simulator
    gate=SealedV2Seal(p)
    sample=p["folds"][p["fold_order"][0]]["main"][0]
    clean=p["clean"][0]
    with patch.object(simulator,"registered",return_value=gate),patch.dict(os.environ,{simulator.ROLE:"evaluate"}):
        env_loader.receive=lambda fp:{"command":"open","row":json.dumps(sample),"paired":True}
        simulator.configure("episode")
        def denied(call):
            try:call()
            except LeakageError:return
            raise AssertionError("Invalid renderer call accepted before registration")
        denied(lambda:env_loader._Channel(sample,"episode",True))
        denied(lambda:env_loader._Channel(clean,"renderer",False))
        denied(lambda:env_loader.receive(None))
        with patch.dict(os.environ,{simulator.ROLE:"deploy"}):
            denied(lambda:env_loader._Channel(clean,"renderer",False))
    assert gate.sealed_hits==4
    return dict(status="PASS",denials=4,interfaces=["parent_channel","worker_open_rpc"],simulations=0)


def main():
    p=static()
    if sys.argv[1]=="preflight":
        print("Static preflight passed; receipt absent" if not RECEIPT.exists() else "Sealed protocol exists")
        return
    if sys.argv[1]!="unseal":raise ValueError(sys.argv[1])
    import fcntl
    with (OUT/"preregister.lock").open("a+") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if RECEIPT.exists():
            from .seal import registered
            registered();return
        write(OUT/"s2_0_transport_tests.json",transport_test(p),once=True)
        p["implementation"]={f.name:digest(f) for f in sorted(CODE.glob("*.py"))}
        p["prior_sealed_tree_digests"]=old_trees()
        write(PROTOCOL,p,once=True,readonly=True)
        write(RECEIPT,dict(status="OPEN_FOR_REGISTERED_ROLES",protocol_sha256=digest(PROTOCOL),dev_lock_sha256=digest(LOCK),
              metadata_hashes=p["hashes"],leakage_sha256=digest(OUT/"s2_0_leakage_tests.json"),
              transport_tests_sha256=digest(OUT/"s2_0_transport_tests.json"),static_audit_sha256=digest(OUT/"s2_0_static_audit.json"),simulations_before_registration=0),once=True,readonly=True)

if __name__=="__main__":main()
