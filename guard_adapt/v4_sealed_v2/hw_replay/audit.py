"""Reconstruct all budget bills, pairing identities, frozen weights and storage invariants."""
from pathlib import Path
from ..runtime import ROOT,OUT,DEV,LIMIT,digest,free,read,write,old_trees,used_bytes
from ..registration import METHODS,PROTOCOL,RECEIPT,verify_lock,LOCK,ANCHOR_SOURCE
from ..seal import registered
from ..report import baserows
from ..runner.streams import paired
from .amendment import validate
from ..frozen.adaptation import bill


def final_audit():
    validate()
    p=read(PROTOCOL);gate=registered()
    assert no_residue()
    assert verify_lock()==p["hashes"] and old_trees()==p["prior_sealed_tree_digests"]
    assert read(RECEIPT)["protocol_sha256"]==digest(PROTOCOL)
    for name,h in p["implementation"].items():assert digest(ROOT/"guard_adapt/v4_sealed_v2"/name)==h
    for a in read(ANCHOR_SOURCE):gate.anchor(a)
    streams=main=safety=checkpoints=rejected=charged=0
    steps=calls=0
    manifests={}
    for g in p["fold_order"]:
        fold=p["folds"][g];low=fold["kind"] in ("light","background")
        for s in ((0,) if low else (0,1,2)):
            reference_roster=None
            for method in METHODS:
                folder=OUT/"streams"/method/g/f"seed-{s}"
                seq=read(folder/"protocol.json")["roster"]
                if reference_roster is None:reference_roster=seq
                assert seq==reference_roster
                doc=read(folder/"stream.json")
                rr=[read(q) for q in sorted(folder.glob("stream-*.json"))]
                assert len(rr)==doc["bill"]["n_deploy"] and bill(rr)==doc["bill"]
                assert 0<len(rr)<=len(seq) and (len(rr)==15 if low else len(rr)==25 or doc["actual_k"]==10)
                k=0
                for r,expected in zip(rr,seq[:len(rr)],strict=True):
                    assert r["instance"]==expected and r["sealed_hits"]==0 and r["prior_effective_updates"]==k
                    gate.require(r["instance"],"train")
                    assert r["called"]==(r["human_steps"]>0)==(r["first_alarm"] is not None)
                    if r.get("admission")=="no_progress":
                        assert r["update"] is None and r["human_samples"]==0
                        charged+=r["human_steps"];rejected+=1
                    if r["admission"]=="cold_start_fallback":
                        a,b=r["fallback_interval"]
                        assert k==0 and r["fallback_gain"]>=.02 and b-a>=10
                    if r["update"]:
                        k+=1
                        assert len(r["update"]["weights_sha256"])==64
                    if low:
                        assert type(r["shadow_success"]) is bool
                        if not r["called"]:assert r["success"]==r["shadow_success"]
                assert k==doc["actual_k"]
                for target in ([5] if low else [5,10]):
                    c=read(folder/f"k{target}/cell.json")
                    pref=rr[:c["bill"]["n_deploy"]]
                    assert c==doc["cells"][str(target)] and bill(pref)==c["bill"]
                    assert c["actual_k"]==sum(r["update"] is not None for r in pref)
                    assert c["rejected_steps"]==sum(r["human_steps"] for r in pref if r["admission"]=="no_progress")
                    assert c["weights_sha256"]==read(folder/f"actual-{c['actual_k']}/weights.json")["weights_sha256"]
                    for side in ("main","clean"):
                        b=baserows(g if side=="main" else "clean")
                        assert paired(b,c["cohorts"][side]["episodes"])==c["cohorts"][side]["vs_base"]
                    t=c["cohorts"]["main"]["vs_base"];net=t["gained"]-t["lost"]
                    assert c["net_ood_episodes"]==net and c["rohe"]==(net/c["bill"]["human_steps"] if c["bill"]["human_steps"] else None)
                    checkpoints+=1
                steps+=doc["bill"]["human_steps"];calls+=doc["bill"]["calls"]
                streams+=1;main+=not low;safety+=low
                manifests[str(folder.relative_to(OUT))]=digest(folder/"stream.json")
    assert (main,safety,checkpoints)==(72,16,160)
    assert gate.sealed_hits==0
    resources=read(OUT/"resources.json")
    minimum=min(resources["minimum_free_bytes"],free())
    size=used_bytes()
    assert minimum>2_000_000_000 and max(size,resources["peak_bytes"])<LIMIT
    result=dict(status="PASS",main_streams=main,safety_streams=safety,checkpoints=checkpoints,calls=calls,human_steps=steps,
                rejected_calls=rejected,charged_rejected_steps=charged,minimum_free_bytes=minimum,footprint_bytes=size,
                peak_bytes=max(size,resources["peak_bytes"]),production_denials=gate.sealed_hits,sample_residue=[],
                dev_lock_sha256=digest(LOCK),prior_sealed_trees=p["prior_sealed_tree_digests"],stream_sha256=manifests)
    write(OUT/"sealed_v2_ledger_audit.json",result)
    return result


def no_residue():
    return not any(OUT.rglob("samples-*.pkl.gz")) and not any(OUT.rglob(".samples-*.tmp"))
