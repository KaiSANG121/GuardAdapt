"""Independent reconstruction of deployment admission, update counts and paired holdouts."""
import collections
import os
from .phase3_seal import B2,OUT,Phase3Seal,fingerprints,key,read,sha

def verify(p,frozen,*,require_complete=True):
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3.seal_v3 import SealV3
    import numpy as np
    lock=fingerprints()
    receipt=read(OUT/"UNSEAL_RECEIPT.json")
    assert lock==receipt["locks"] and receipt["protocol_sha256"]==sha((OUT/"phase3_protocol.json").read_bytes())
    assert receipt["audit_pre_sha256"]==sha((OUT/"audit_pre.json").read_bytes())
    assert receipt["leakage_tests_sha256"]==sha((OUT/"p3_0_leakage_tests.json").read_bytes())
    for name in ("phase3_protocol.json","UNSEAL_RECEIPT.json"):
        assert not (OUT/name).stat().st_mode & 0o222
    g=Phase3Seal(p)
    assert len(frozen)==505 and len({key(r["instance"]) for r in frozen})==505
    registry={key(r["instance"]):r for r in frozen}
    fp=OUT/"driver.log"
    logged_errors=sum("LeakageError:" in s for s in fp.read_text(errors="replace").splitlines())
    assert not logged_errors and SealV3.from_disk().sealed_hits==0
    stats=collections.Counter()
    for path in sorted([*(OUT/"main").glob("*/*/*/stream.json"),*(OUT/"sanity").glob("*/*/stream.json")]):
        folder=path.parent
        stream=read(path)
        variant=stream["variant_id"];method=stream["method"]
        rows=p["folds"][variant]["stream"]
        if stream["stream_seed"]:
            perm=np.random.default_rng(seed("stream-order",variant,stream["stream_seed"])).permutation(len(rows))
            rows=[rows[i] for i in perm]
        records=[read(f) for f in sorted(folder.glob("stream-*.json"))]
        assert len(records)==stream["n_stream"] and records
        assert len(records)==len(list(folder.glob("deployed-*.json")))
        updates,steps,calls=0,0,0
        targets=stream["targets"]
        by_k={}
        for i,r in enumerate(records):
            assert r["instance"]==rows[i] and r["instance_id"]==r["instance"]["variant_id"]+"#init="+str(r["instance"]["init_index"])
            g.require(r["instance"],"deploy")
            g.require(r["instance"],"train")
            assert r["effective_update"]==bool(r["human_samples"])==bool(r["update"])
            assert r["called"]==(r["first_alarm"] is not None)
            steps+=r["human_steps"]
            calls+=r["called"]
            if r["update"]:
                u=r["update"]
                updates+=1
                assert len(u["weights_sha256"])==64
                if method=="FlowDAgger":
                    assert u["lr"]==.0003 and u["steps"]==50 and u["batch"]==32
                else:
                    assert u["lr"]==(.0002 if updates<=5 else .0001) and u["steps"]==40 and u["samples_per_step"]==16
                    assert u["clean_replay_per_step"]==(2 if method=="CleanReplay-12.5%" else 0)
                    assert u["anchor_per_step"]==(0 if method=="CleanReplay-12.5%" else 4)
                if updates in targets:
                    by_k[updates]=(len(records[:i+1]),steps,calls)
        assert stream["actual_k"]==updates and stream["calls"]==calls
        assert updates==max(targets) or len(records)==len(rows)
        for c in stream["cells"]:
            target=c["target_k"]
            assert c["actual_k"]==min(target,updates)
            n,st,cl=by_k.get(target,(len(records),steps,calls))
            assert (c["n_stream"],c["human_steps"],c["calls"])==(n,st,cl)
            for side,rr in (("main",p["folds"][variant]["main"]),("clean",p["clean"])):
                cohort=c[side]; raw=cohort["evidence"]
                if raw=="frozen":
                    assert c["actual_k"]==0
                    actual=[registry[key(row)] for row in rr]
                else:
                    actual=[read(f) for f in sorted((OUT/raw).glob("episode-*.json"))]
                assert len(actual)==len(rr)==cohort["sr"]["n"]
                assert sum(r["success"] for r in actual)==cohort["sr"]["count"]
                for s,row,e in zip(actual,rr,cohort["episodes"],strict=True):
                    g.require(row,"evaluate")
                    assert s["instance"]==row and s["pair_seed"]==e["pair_seed"]==registry[key(row)]["pair_seed"]
                    assert s["success"]==e["success"] and s["instance_id"]==e["instance_id"]
                    assert s["t"]==list(range(0,s["steps"],5)) and len(s["t"])==len(s["bridge"])==len(s["dd"])
                stats["paired_holdout_outcomes"]+=len(rr)
            stats["exhausted_checkpoints"]+=c["status"]=="STREAM_EXHAUSTED"
            stats["holdout_checkpoints"]+=1
        stats["committed_streams"]+=1
        stats["deployed_episodes"]+=len(records)
        stats["effective_updates"]+=updates
    if require_complete:
        assert stats["committed_streams"]==74 and stats["holdout_checkpoints"]==144
        assert stats["paired_holdout_outcomes"]==140*46+4*45
        assert not list(OUT.rglob("samples-*.pkl.gz"))
    disks=read(OUT/"disk_samples.json")
    assert disks["min_free_GB"]>150
    return dict(status="PASS",**stats,logged_unexpected_leakage_errors=logged_errors,
                legacy_sealed_hits=SealV3.from_disk().sealed_hits,min_sampled_free_GB=disks["min_free_GB"],
                disk_samples=disks["observations"],receipt_sha256=sha((OUT/"UNSEAL_RECEIPT.json").read_bytes()))
