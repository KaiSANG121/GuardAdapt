"""Preregistered paired Dev-lock comparisons on six OOD folds and four safety folds."""
from statistics import mean,stdev
from .runtime import OUT,read,write,digest
from .registration import METHODS,PROTOCOL
from guard_adapt.v3.monitor_v3 import mcnemar,wilson

ALL=("Base",*METHODS)
TIMELY="TimelyDAgger-Fair"


def path(m,g,s):
    return OUT/"streams"/m/g/f"seed-{s}"


def baserows(key):
    return [read(p) for p in sorted((OUT/"base"/key).glob("episode-*.json"))]


def cell(m,g,s,k):
    if m!="Base":return read(path(m,g,s)/f"k{k}/cell.json")
    return dict(group=g,seed=s,actual_k=0,bill=dict(calls=0,human_steps=0,rejected_calls=0,fallbacks=0,n_deploy=0),
                net_ood_episodes=0,rejected_steps=0,cohorts={q:dict(episodes=baserows(g if q=="main" else "clean")) for q in ("main","clean")})


def summarize(rows):
    rates={}
    for side in ("main","clean"):
        episodes=[r for c in rows for r in c["cohorts"][side]["episodes"]]
        n=len(episodes);wins=sum(r["success"] for r in episodes)
        rates[side]=dict(successes=wins,n=n,sr=wins/n if n else None)
    steps=sum(c["bill"]["human_steps"] for c in rows);net=sum(c["net_ood_episodes"] for c in rows)
    return dict(**rates,net_ood=net,calls=sum(c["bill"]["calls"] for c in rows),human_steps=steps,
                pv_rejected_steps=sum(c["rejected_steps"] for c in rows),rohe=net/steps if steps else None)


def compare(a,b,side):
    before=[];after=[]
    for x,y in zip(a,b,strict=True):
        xx=x["cohorts"][side]["episodes"];yy=y["cohorts"][side]["episodes"]
        assert [(r["instance_id"],r["seed"]) for r in xx]==[(r["instance_id"],r["seed"]) for r in yy]
        before.extend(r["success"] for r in yy);after.extend(r["success"] for r in xx)
    return mcnemar(before,after)


def safety(groups):
    result={};vectors={m:[] for m in ALL}
    for g in groups:
        result[g]={};orders={}
        for m in ALL:
            if m=="Base":
                rows=baserows(g+"_deployment")
                pairs=[(False,r["success"]) for r in rows]
                costs=dict(n_deploy=len(rows),calls=0,human_steps=0);net=0
            else:
                d=path(m,g,0);s=read(d/"stream.json")
                rows=[read(q) for q in sorted(d.glob("stream-*.json"))]
                pairs=[(r["called"],r["shadow_success"]) for r in rows]
                costs=s["bill"];net=s["cells"]["5"]["net_ood_episodes"]
            assert len(rows)==costs["n_deploy"]==15
            orders[m]=[(r["instance_id"],r["instance"]["seed"]) for r in rows]
            assert orders[m]==orders["Base"]
            calls=sum(c for c,h in pairs);healthy=sum(h for c,h in pairs);false=sum(c and h for c,h in pairs)
            assert calls==costs["calls"]
            result[g][m]=dict(n=15,calls=calls,healthy=healthy,false_calls=false,human_steps=costs["human_steps"],net_main=net,
                          call_rate=calls/15,h_fpr=false/healthy if healthy else None,
                          call_wilson=wilson(calls,15),h_fpr_wilson=wilson(false,healthy))
            vectors[m]+=pairs
    def tests(before,after):
        jointly=[(a,b) for a,b in zip(before,after,strict=True) if a[1] and b[1]]
        return dict(calls=mcnemar([c for c,h in before],[c for c,h in after]),
                    false_calls_per_deployment=mcnemar([c and h for c,h in before],[c and h for c,h in after]),
                    h_fpr_jointly_healthy=mcnemar([a[0] for a,b in jointly],[b[0] for a,b in jointly]))
    comparisons={}
    for i,g in enumerate(groups):
        comparisons[g]={m:tests(vectors[m][i*15:(i+1)*15],vectors["v4.2"][i*15:(i+1)*15]) for m in ALL[:-1]}
    comparisons["pooled"]={m:tests(vectors[m],vectors["v4.2"]) for m in ALL[:-1]}
    pooled={}
    for m,v in vectors.items():
        assert len(v)==60
        h=sum(ok for _,ok in v);f=sum(c and ok for c,ok in v);n=sum(c for c,_ in v)
        pooled[m]=dict(n=60,calls=n,healthy=h,false_calls=f,call_rate=n/60,h_fpr=f/h if h else None,
                       call_wilson=wilson(n,60),h_fpr_wilson=wilson(f,h),
                       human_steps=sum(result[g][m]["human_steps"] for g in groups),net_main=sum(result[g][m]["net_main"] for g in groups))
    return dict(by_group=result,pooled=pooled,paired=comparisons)


def metrics(seeds):
    p=read(PROTOCOL)
    main=[g for g in p["fold_order"] if p["folds"][g]["kind"] in ("camera","noise")]
    low=[g for g in p["fold_order"] if g not in main]
    safety_result=safety(low)
    res=dict(protocol_sha256=digest(PROTOCOL),identity=p["identity"],seeds=seeds,by_budget={},safety=safety_result,
             uncertainty="Wilson and exact tests for paired, distinct instances within seed. Shared Clean panel tests per fold/seed; across-seed sample SD, repeated instances not counted as independent.")
    for k in (5,10):
        def cells(method):return [cell(method,g,s,k) for s in seeds for g in main]
        allrows={m:cells(m) for m in ALL}
        block=dict(methods={},pairwise={},attained={})
        res["by_budget"][str(k)]=block
        for m,cc in allrows.items():
            summary=summarize(cc)
            summary["achieved"]=sum(c["actual_k"]==k for c in cc)
            summary["cells"]=len(cc)
            summary["by_seed"]={};summary["families"]={};summary["per_cell"]={}
            for s in seeds:
                sub=[c for c in cc if c["seed"]==s];r=summarize(sub)
                r["main"]["wilson95"]=wilson(r["main"]["successes"],r["main"]["n"])
                summary["by_seed"][str(s)]=r
                for c in sub:
                    entry=summarize([c])
                    for side in ("main","clean"):
                        a=entry[side];a["wilson95"]=wilson(a["successes"],a["n"])
                    entry["actual_k"]=c["actual_k"]
                    summary["per_cell"][f"{c['group']}/seed-{s}"]=entry
            for side in ("main","clean"):
                values=[x[side]["sr"] for x in summary["by_seed"].values()]
                summary[side].update(mean=mean(values),sample_sd=stdev(values) if len(seeds)>1 else None)
            for kind in ("camera","noise"):
                sub=[c for c in cc if p["folds"][c["group"]]["kind"]==kind]
                sr=summarize(sub);ss=[]
                for s in seeds:
                    rr=summarize([c for c in sub if c["seed"]==s])["main"]
                    ss.append(dict(**rr,wilson95=wilson(rr["successes"],rr["n"])))
                sr.update(by_seed=ss,sample_sd=stdev(a["sr"] for a in ss) if len(ss)>1 else None)
                summary["families"][kind]=sr
            low_result=safety_result["pooled"][m]
            total=summary["human_steps"]+low_result["human_steps"];gain=summary["net_ood"]+low_result["net_main"]
            summary["all_flows"]=dict(human_steps=total,low_shift_steps=low_result["human_steps"],net=gain,
                                      rohe=gain/total if total else None,ood_gain_per_all_steps=summary["net_ood"]/total if total else None)
            block["methods"][m]=summary
        v=allrows["v4.2"]
        for m,c in allrows.items():
            if m=="v4.2":continue
            tests={}
            block["pairwise"][m]=tests
            for s in seeds:
                a=[x for x in v if x["seed"]==s];b=[x for x in c if x["seed"]==s]
                t=dict(overall=compare(a,b,"main"),by_fold={},by_family={})
                for xx,yy in zip(a,b,strict=True):
                    t["by_fold"][xx["group"]]={q:compare([xx],[yy],q) for q in ("main","clean")}
                for kind in ("camera","noise"):
                    t["by_family"][kind]=compare([x for x in a if p["folds"][x["group"]]["kind"]==kind],
                                                  [x for x in b if p["folds"][x["group"]]["kind"]==kind],"main")
                tests[str(s)]=t
            if m=="Base":continue
            pairs=[(x,y) for x,y in zip(v,c,strict=True) if x["actual_k"]==y["actual_k"]==k]
            block["attained"][m]=dict(n=len(pairs),pairs=[[x["group"],x["seed"]] for x,y in pairs],
                                     v42=summarize([x for x,y in pairs]),comparator=summarize([y for x,y in pairs]))
    return res


def fmt(x,percent=False):
    return "—" if x is None else (f"{100*x:.2f}%" if percent else f"{x:.6f}")


def render(d):
    lines=["# Sealed v2 "+("终局报告" if len(d["seeds"])==3 else "Seed-0 中期报告"),"",d["identity"],"",
           "所有方法使用相同的配对实例和种子。主榜按六折等权汇总，流在达到预算前耗尽时保留最后实际权重。每个低偏移折完整结算 15 局；第五次更新后固定权重。","",
           "| K | 方法 | OOD 成功/局 | OOD SR ± 种子 SD | Clean SR ± 种子 SD | 相机 SR | 噪声 SR | 达到预算/流数 | calls | 人工步 | 拒收计费步 | OOD ROHE | 全流 ROHE |",
           "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,b in d["by_budget"].items():
        for m,v in b["methods"].items():
            a,c=v["main"],v["clean"]
            lines.append(f"| {k} | {m} | {a['successes']}/{a['n']} | {fmt(a['mean'],True)} ± {fmt(a['sample_sd'],True)} | {fmt(c['mean'],True)} ± {fmt(c['sample_sd'],True)} | {fmt(v['families']['camera']['main']['sr'],True)} | {fmt(v['families']['noise']['main']['sr'],True)} | {v['achieved']}/{v['cells']} | {v['calls']} | {v['human_steps']} | {v['pv_rejected_steps']} | {fmt(v['rohe'])} | {fmt(v['all_flows']['rohe'])} |")
    lines+=["","各预算的全流 ROHE 将低偏移四折的配对净增成功数和全部人工步各计一次。预算间共享部署前缀，分别结算。Wilson 区间按种子列出；相同的留出实例跨种子复用，30 个 Clean 实例跨折复用。","",
            "| K | 对照 | 同达标单元 | v4.2 OOD SR | 对照 OOD SR | v4.2 ROHE | 对照 ROHE |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for k,b in d["by_budget"].items():
        for m,v in b["attained"].items():
            x,y=v["v42"],v["comparator"]
            lines.append(f"| {k} | {m} | {v['n']} | {fmt(x['main']['sr'],True)} | {fmt(y['main']['sr'],True)} | {fmt(x['rohe'])} | {fmt(y['rohe'])} |")
    lines+=["","| 折 | 方法 | 求助/部署 | 误报/反事实健康 | 人工步 |","|---|---|---:|---:|---:|"]
    for g,methods in (list(d["safety"]["by_group"].items())+[("合并",d["safety"]["pooled"])]):
        for m,v in methods.items():
            lines.append(f"| {g} | {m} | {v['calls']}/{v['n']} | {v['false_calls']}/{v['healthy']} | {v['human_steps']} |")
    lines+=["","| 低偏移折 | v4.2 对照 | 共同部署数 | 求助精确双侧 p | 每部署误报 p | 共同健康数 | 共同健康误报 p |","|---|---|---:|---:|---:|---:|---:|"]
    for g,methods in d["safety"]["paired"].items():
        for m,v in methods.items():
            a,b=v["calls"],v["h_fpr_jointly_healthy"]
            lines.append(f"| {g} | {m} | {a['n_pairs']} | {fmt(a['p_exact'])} | {fmt(v['false_calls_per_deployment']['p_exact'])} | {b['n_pairs']} | {fmt(b['p_exact'])} |")
    lines+=["","| K | seed | 方法 | OOD SR | Wilson 95% | v4.2 相对该法得/失 | McNemar 双侧 p |","|---:|---:|---|---:|---:|---:|---:|"]
    for k,b in d["by_budget"].items():
        for s in d["seeds"]:
            for m,v in b["methods"].items():
                a=v["by_seed"][str(s)]["main"];lo,hi=a["wilson95"]
                t=b["pairwise"].get(m,{}).get(str(s),{}).get("overall")
                pair=f"{t['gained']}/{t['lost']}" if t else "—"
                lines.append(f"| {k} | {s} | {m} | {fmt(a['sr'],True)} | {fmt(lo,True)}–{fmt(hi,True)} | {pair} | {fmt(t['p_exact']) if t else '—'} |")
    return "\n".join(lines)+"\n"


def tex(d):
    lines=[r"\begin{tabular}{rlrrrrrr}",r"\hline",r"$K$ & Method & OOD SR (\%) & Seed SD (pp) & Clean SR (\%) & Camera (\%) & Noise (\%) & ROHE \\",r"\hline"]
    for k,b in d["by_budget"].items():
        for m,x in b["methods"].items():
            vals=[x["main"]["mean"],x["main"]["sample_sd"],x["clean"]["mean"],x["families"]["camera"]["main"]["sr"],x["families"]["noise"]["main"]["sr"]]
            lines.append(" & ".join([k,m,*[f"{100*y:.2f}" for y in vals],fmt(x["rohe"]).replace("—","--")])+r" \\")
    return "\n".join([*lines,r"\hline",r"\end{tabular}",""])


def publish(seeds):
    d=metrics(seeds)
    full=len(seeds)==3
    fn="sealed_v2_metrics.json" if full else "sealed_v2_seed0_metrics.json"
    md="SEALED_V2_FINAL_REPORT.md" if full else "SEALED_V2_SEED0_INTERIM.md"
    report=render(d)
    if full:
        audit=read(OUT/"sealed_v2_ledger_audit.json")
        d["audit"]=audit
        report+=f"\n## 终局审计\n\n{audit['main_streams']} 条主流、{audit['safety_streams']} 条安全流完成。核对 {audit['checkpoints']} 份账单，拒收救场全额计费。最低磁盘 {audit['minimum_free_bytes']/1e9:.3f} GB，封存角色违规 {audit['production_denials']}。\n"
        write(OUT/"paper_tables_sealed_v2.tex",tex(d),once=True)
    write(OUT/md,report,once=True);write(OUT/fn,d,once=True)
    rates=[]
    for short,m in (("v42","v4.2"),("timely",TIMELY),("elapsed","Elapsed-ArmC"),("v31","v3.1")):
        rates.extend(f"K{k}_{short}={d['by_budget'][k]['methods'][m]['main']['mean']:.4%}" for k in ("5","10"))
    if full:rates.append("sanity_p="+str(d["safety"]["paired"]["pooled"][TIMELY]["calls"]["p_exact"]))
    else:rates.extend(f"sanity_{short}_calls={d['safety']['pooled'][m]['calls']}/60" for short,m in (("v42","v4.2"),("timely",TIMELY)))
    message=("SEALED_V2_FINAL_DONE: " if full else "SEALED_V2_SEED0_INTERIM: ")+", ".join(rates)
    return dict(message=message,metrics=fn,report=md,hashes={n:digest(OUT/n) for n in (fn,md)})
