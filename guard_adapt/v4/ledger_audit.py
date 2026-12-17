"""Independently reconcile both checkpoint bills to their ordered deployment records."""
from .runtime import OUT,V3,configure,read,write


def verify(receipt="ledger_audit.json"):
    guard=configure()
    streams=archived=checkpoints=filtered=charged=0
    for path in sorted((OUT/"streams").glob("*/*/seed-*/stream.json")):
        folder=path.parent
        summary=read(path)
        protocol=read(folder/"protocol.json")
        roster=protocol["roster"]
        assert summary["group"]==protocol["group"] and summary["seed"]==protocol["seed"]
        n=summary["bill"]["n_deploy"]
        source=folder
        original=summary["cells"][str(max(protocol["targets"]))].get("archive_source")
        if original:
            source=V3/"phase2b_baselines/cells/b4"/summary["group"]/f"seed-{summary['seed']}"
            assert __import__("pathlib").Path(original).resolve().is_relative_to(source.resolve())
            archived+=1
        for row in roster[:n]:
            guard.check(row)
            guard.assert_open("libero_10/"+row["task"],row["init_index"])
        ledger=[read(source/f"stream-{i:03d}.json") for i in range(n)]
        completed_updates=0
        for expected,r in zip(roster[:n],ledger,strict=True):
            assert r["instance"]==expected and r["sealed_hits"]==0
            assert r["called"]==(r["first_alarm"] is not None)==(r["human_steps"]>0)
            assert r["human_steps"]<=(60 if protocol["rule"]=="fixed60" else 120)
            if r.get("admission")=="no_progress":
                assert r["called"] and r["human_samples"]==0 and r["update"] is None
                filtered+=1
                charged+=r["human_steps"]
            if r.get("admission")=="cold_start_fallback":
                start,stop=r["fallback_interval"]
                assert r["update"] and 0<=start<stop<=r["human_steps"] and r["human_samples"]==stop-start
                if summary["method"].startswith("v4.2"):
                    assert completed_updates == r["prior_effective_updates"] == 0
                    assert stop-start >= 10 and r["fallback_gain"] >= .02
            completed_updates += int(r["update"] is not None)
        for target in protocol["targets"]:
            c=read(folder/f"k{target}/cell.json")
            assert c==summary["cells"][str(target)]
            prefix=ledger[:c["bill"]["n_deploy"]]
            assert len(prefix)==c["bill"]["n_deploy"]
            assert sum(r["called"] for r in prefix)==c["bill"]["calls"]
            assert sum(r["human_steps"] for r in prefix)==c["bill"]["human_steps"]
            assert sum(r["update"] is not None for r in prefix)==c["actual_k"]
            assert sum(r.get("admission")=="no_progress" for r in prefix)==c["bill"]["rejected_calls"]
            assert sum(r.get("admission")=="cold_start_fallback" for r in prefix)==c["bill"]["fallbacks"]
            net=c["cohorts"]["main"]["vs_base"]["gained"]-c["cohorts"]["main"]["vs_base"]["lost"]
            steps=c["bill"]["human_steps"]
            assert c["net_ood_episodes"]==net and c["rohe"]==(net/steps if steps else None)
            checkpoints+=1
        assert not list(folder.glob("samples-*.pkl.gz"))
        streams+=1
    result=dict(committed_streams=streams,reused_historical_streams=archived,verified_checkpoint_bills=checkpoints,
                pv_rejected_calls_across_unique_streams=filtered,charged_steps_from_rejected_calls=charged,sealed_hits=guard.sealed_hits)
    write(OUT/receipt,result)
    return result


if __name__=="__main__":
    print(verify())
