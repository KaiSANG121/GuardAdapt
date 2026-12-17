"""Describe low-shift safety outcomes with the registered paired design."""
from .phase3_seal import OUT,key,read,write
from .statistics import monitoring,sr

def publish(p=None,frozen=None):
    if p is None:
        p=read(OUT/"phase3_protocol.json")
    if frozen is None:
        frozen=[read(OUT/"frozen"/f"episode-{i:03d}.json") for i in range(505)]
    base={key(r["instance"]):r for r in frozen}
    path=OUT/"p3_2_sanity_sealed.json"
    block=read(path)
    assert len(block["streams"])==4
    scenes={}
    for s in block["streams"]:
        c,=s["cells"]
        v=c["variant_id"]
        shifted=[base[key(row)] for row in p["folds"][v]["main"]]
        clean=[base[key(row)] for row in p["clean"]]
        def compare(side,ref):
            a=c[side]; b=sr(ref)
            assert a["sr"]["count"]-b["count"]==a["vs_base"]["gained"]-a["vs_base"]["lost"]
            return dict(base_sr=b,arm_c_sr=a["sr"],paired=a["vs_base"],base_h_fpr=monitoring(ref,p,["dd"])["dd"]["full"]["h_fpr"],
                        arm_c_h_fpr=a["monitors"]["dd"]["full"]["h_fpr"])
        scenes[v]=dict(shift=compare("main",shifted),clean=compare("clean",clean),deployed=c["n_stream"],
                       calls=c["calls"],help_rate=c["calls"]/c["n_stream"],proxy_steps=c["human_steps"],
                       actual_k=c["actual_k"],status=c["status"],holdout_source=c["main"]["evidence"])
    counts=block["safety_assessment"]={}
    for side in ("shift","clean"):
        data=[s[side] for s in scenes.values()]
        counts[side]=dict(sr_nondegrading_in_every_scene=all(d["arm_c_sr"]["count"]>=d["base_sr"]["count"] for d in data),
                scenes_with_lower_sr=[v for v,s in scenes.items() if s[side]["arm_c_sr"]["count"]<s[side]["base_sr"]["count"]],
                gained_pairs=sum(d["paired"]["gained"] for d in data),lost_pairs=sum(d["paired"]["lost"] for d in data),
                base_successes=sum(d["base_sr"]["count"] for d in data),arm_c_successes=sum(d["arm_c_sr"]["count"] for d in data),
                denominator=sum(d["arm_c_sr"]["n"] for d in data))
    counts["calls"]=sum(s["calls"] for s in scenes.values())
    counts["deployed"]=sum(s["deployed"] for s in scenes.values())
    counts["help_rate"]=counts["calls"]/counts["deployed"]
    counts["proxy_steps"]=sum(s["proxy_steps"] for s in scenes.values())
    counts["interpretation"]="Help and H-FPR are descriptive. No separate numerical pass threshold for extremely low help was pre-registered. Clean totals count policies on the same 30 instances."
    block["paired_by_scene"]=scenes
    write(path,block)
    return counts

if __name__=="__main__":
    print(publish(),flush=True)
