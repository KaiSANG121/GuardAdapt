"""Check typed Dev episode identities and their clean-renderer source initializations."""
from .runtime import ROOT,V3,OUT,configure,read,write

def main():
    guard=configure()
    folds=read(ROOT/"outputs/guard_adapt_diag_e/schedules_e.json")
    for s in read(V3/"overnight_p1_p2a/sanity/schedule.json"):
        folds[s["group"]]=s["fold"]
    anchors=read(ROOT/"outputs/guard_adapt_gate0/pilot/clean_anchor_source.json")
    anchors={(r["variant_id"],r["init_index"]) for r in anchors}
    for v,i in anchors:
        guard.assert_open(v,i)
    results={}
    for name,f in folds.items():
        def typed(rows):
            return {(r["variant_id"],r["init_index"]) for r in rows}
        def source(rows):
            return {("libero_10/"+r["task"],r["init_index"]) for r in rows}
        for rows in f.values():
            for r in rows:
                guard.check(r)
                guard.assert_open("libero_10/"+r["task"],r["init_index"])
        clean=f.get("clean",[])
        train=f["stream"]
        results[name]=dict(stream_main=len(typed(train)&typed(f["main"])),stream_clean=len(typed(train)&typed(clean)),
                           anchors_clean=len(anchors&typed(clean)),anchors_main=len(anchors&typed(f["main"])),
                           paired_source_clean=len(source(train)&typed(clean)),paired_source_main=len(source(train)&source(f["main"])),
                           anchor_source_main=len(anchors&source(f["main"])))
    assert all(n==0 for counts in results.values() for n in counts.values()),results
    print("Dev split audit",len(results),"groups, all overlaps zero")
    write(OUT/"split_audit.json",dict(groups=results,sealed_hits=guard.sealed_hits))

if __name__=="__main__":
    main()
