"""Build the three tables from verified episode-level paired receipts."""
from collections import Counter
from itertools import combinations
from statistics import mean,stdev
from .phase3_seal import OUT, CODE, encoded, key, read, sha, write
from .statistics import monitoring, paired, sr

METHODS=["GuardAdapt","FlowDAgger","CleanReplay-12.5%","Arm D","TimelyDAgger"]
FAMILY=["camera","init_state","layout","noise","light","background","clean","all"]
LABEL={"camera":"Camera","init_state":"InitState","layout":"Layout","noise":"Noise","light":"Light","background":"Background",
       "clean":"Clean","all":"All","dd":"dd static","aci":"dd ACI","elapsed":"Elapsed","bridge":"Bridge-PCA"}
SHORT={"GuardAdapt":"GA","FlowDAgger":"Flow","CleanReplay-12.5%":"CR","Arm D":"D","TimelyDAgger":"TD","Base":"Base"}

def build_tables(p,frozen):
    base={key(r["instance"]):r for r in frozen}
    variants=[v for v,f in p["folds"].items() if f["kind"] in ("camera","noise")]
    def baseline(v,cohort):
        rows=p["clean"] if cohort=="clean" else p["folds"][v]["main"]
        return [base[key(row)] for row in rows]
    stream_paths=sorted((OUT/"main").glob("*/*/seed-*/stream.json"))
    cells={}
    for path in stream_paths:
        s=read(path)
        for c in s["cells"]:
            ck=c["method"],c["stream_seed"],c["target_k"],c["variant_id"]
            assert ck not in cells and c["actual_k"]<=c["target_k"]
            assert c["status"]==("PASS" if c["actual_k"]==c["target_k"] else "STREAM_EXHAUSTED")
            for side in ("main","clean"):
                assert paired(c[side]["episodes"],baseline(c["variant_id"],side))==c[side]["vs_base"]
            cells[ck]=c
    assert len(cells)==140 and len(stream_paths)==70
    by_run={};comparisons={};multiseed={}
    for t in (5,10):
        for m in ["Base",*METHODS]:
            for seed in ([0,1,2] if m=="GuardAdapt" else [0]):
                data={}
                def cell(v):
                    return cells[m,seed,t,v]
                def main(v):
                    if m=="Base":
                        return baseline(v,"main")
                    c=cell(v)
                    if c["actual_k"]==0:
                        result=baseline(v,"main")
                    else:
                        result=[read(f) for f in sorted((OUT/c["main"]["evidence"]).glob("episode-*.json"))]
                    assert len(result)==16 and all(r["instance"]==s for r,s in zip(result,p["folds"][v]["main"],strict=True))
                    return [dict(r,gate_tau=c["gate_threshold"]) for r in result] if m=="TimelyDAgger" else result
                def clean(v):
                    return cell(v)["clean"]["episodes"] if m!="Base" else baseline(v,"clean")
                for fam in ("camera","noise","all"):
                    selected=[v for v in variants if fam=="all" or p["folds"][v]["kind"]==fam]
                    rr=[r for v in selected for r in main(v)]
                    control=[r for v in selected for r in baseline(v,"main")]
                    matches=paired(rr,control)
                    resources=[cell(v) for v in selected] if m!="Base" else []
                    steps=sum(c["human_steps"] for c in resources)
                    total_updates=sum(c["actual_k"] for c in resources)
                    seconds=sum(c["update_seconds"] for c in resources)
                    detector="active_bridge" if m=="TimelyDAgger" else "dd"
                    data[fam]=dict(ood_sr=sr(rr),vs_base=matches,proxy_steps=steps,calls=sum(c["calls"] for c in resources),
                            rohe=(matches["gained"]-matches["lost"])/steps if steps else None,update_seconds=seconds,
                            mean_update_s=seconds/total_updates if total_updates else None,
                            peak_training_GiB=max((c["peak_training_GiB"] for c in resources),default=0),
                            peak_evaluation_GiB=max((c["peak_evaluation_GiB"] for c in resources),default=None),
                            actual_k_by_shift={c["variant_id"]:c["actual_k"] for c in resources},
                            stream_exhausted=sum(c["status"]=="STREAM_EXHAUSTED" for c in resources),
                            monitors=monitoring(rr,p,[detector])[detector],
                            clean_macro_sr=mean(sr(clean(v))["value"] for v in selected),
                            clean_by_shift={v:dict(sr=sr(clean(v)),vs_base=paired(clean(v),baseline(v,"clean"))) for v in selected})
                by_run[f"{m}/s{seed}/k{t}"]=data
        for fam in ("camera","noise","all"):
            selected=[v for v in variants if fam=="all" or p["folds"][v]["kind"]==fam]
            comparisons[f"{fam}/k{t}"]={}
            def outcomes(m,v,cohort):
                return baseline(v,cohort) if m=="Base" else cells[m,0,t,v][cohort]["episodes"]
            for a,b in combinations(["Base",*METHODS],2):
                comparison=paired([r for v in selected for r in outcomes(b,v,"main")],[r for v in selected for r in outcomes(a,v,"main")])
                comparison["clean_by_shift"]={v:paired(outcomes(b,v,"clean"),outcomes(a,v,"clean")) for v in selected}
                comparisons[f"{fam}/k{t}"][f"{b} vs {a}"]=comparison
            three=[by_run[f"GuardAdapt/s{s}/k{t}"][fam] for s in (0,1,2)]
            rates=[x["ood_sr"]["value"] for x in three]
            cr=[x["clean_macro_sr"] for x in three]
            multiseed[f"{fam}/k{t}"]=dict(mean=mean(rates),sample_sd=stdev(rates),wilson_by_seed=[x["ood_sr"]["wilson95"] for x in three],
                 clean_macro_mean=mean(cr),clean_macro_sample_sd=stdev(cr))
    sanity=read(OUT/"p3_2_sanity_sealed.json")
    low={}
    for s in sanity["streams"]:
        v=s["variant_id"]
        c,=s["cells"]
        rb=baseline(v,"main")
        low[v]=dict(base_sr=sr(rb),base_calls=0,base_proxy_steps=0,base_clean_sr=sr(baseline(v,"clean")),
                    base_monitor=monitoring(rb,p,["dd"])["dd"],arm_c=c)
    return dict(by_run=by_run,pairwise_seed0=comparisons,arm_c_three_seeds=multiseed),low

def number(x,digits=3):
    return "--" if x is None else f"{x:.{digits}f}"

def rate(x):
    return number(None if x is None else 100*x,1)

def panel(col,header,rows):
    nl=r" \\"
    return [r"\begin{tabular}{"+col+"}",r"\toprule"," & ".join(header)+nl,r"\midrule",
            *[" & ".join(str(v) for v in r)+nl for r in rows],r"\bottomrule",r"\end{tabular}"]

def latex(t1,t2,t3):
    def start(title,label):
        return [r"\begin{table*}[t]",r"\centering",r"\caption{"+title+"}",r"\label{tab:"+label+"}",
                r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}"]
    def end():
        return [r"\endgroup",r"\end{table*}",""]
    lines=["% Requires booktabs. All percentages use autonomous holdouts.",
           "% GA = GuardAdapt, CR = CleanReplay-12.5%, D = unisolated Arm D, TD = TimelyDAgger."]
    lines+=start("Sealed persistent shifts. Camera and noise each have 80 unique OOD episodes. Each adapted policy sees the same 30 clean holdouts. Rates are percentages. Brackets are 95\\% Wilson intervals.","p3-main")
    def ci(q):
        return rate(q["value"])+" ["+", ".join(rate(x) for x in q["wilson95"])+"]"
    rows=[]
    for t in (5,10):
        for m in ["Base",*METHODS]:
            for seed in ([0,1,2] if m=="GuardAdapt" else [0]):
                if m=="Base" and t==10:
                    continue
                d=t1["by_run"][f"{m}/s{seed}/k{t}"]
                u=d["all"];k="--" if m=="Base" else t
                rows.append([SHORT[m],k,seed,*[ci(d[f]["ood_sr"]) for f in ("camera","noise","all")],
                       rate(u["clean_macro_sr"]),u["proxy_steps"],number(u["rohe"],4),number(u["update_seconds"],0),
                       number(u["peak_training_GiB"],1),number(u["peak_evaluation_GiB"],1)])
        vals=[t1["arm_c_three_seeds"][f"{f}/k{t}"] for f in ("camera","noise","all")]
        rows.append(["GA",t,r"$\mu\pm s$",*[rate(q["mean"])+r"$\pm$"+rate(q["sample_sd"]) for q in vals],
                     rate(vals[-1]["clean_macro_mean"])+r"$\pm$"+rate(vals[-1]["clean_macro_sample_sd"]),*["--"]*5])
    lines+=panel("lrr"+"c"*4+"rrrrr",["Method","$K$","Seed","Camera SR","Noise SR","OOD SR","Clean SR","Steps","ROHE","Upd. s","Train GiB","Eval GiB"],rows)
    lines+=[r"\par\smallskip"]
    rows=[]
    for m in METHODS:
        for t in (5,10):
            d=t1["by_run"][f"{m}/s0/k{t}"]["all"]
            fmt=lambda a:" / ".join([number(a["auroc"]),rate(a["recall"]["value"]),rate(a["h_fpr"]["value"])]) if a else "--"
            ps=[]
            for ref in ["Base",*METHODS]:
                if ref==m:
                    ps.append("--")
                    continue
                comp=t1["pairwise_seed0"][f"all/k{t}"]
                q=comp.get(f"{m} vs {ref}",comp.get(f"{ref} vs {m}"))
                ps.append(f"{q['p_exact']:.3g}")
            rows.append([SHORT[m],t,fmt(d["monitors"]["full"]),fmt(d["monitors"]["same_window"]),*ps])
    lines+=panel("lrccrrrrrr",["Seed 0","$K$","Full AUC/R/FPR","$T_{cut}$ AUC/R/FPR","$p_B$","$p_{GA}$","$p_{Flow}$","$p_{CR}$","$p_D$","$p_{TD}$"],rows)
    lines+=[r"\par\smallskip\parbox{0.97\textwidth}{Clean SR is the shift-macro average on the same 30 instances. Exact two-sided McNemar tests pair unique OOD instances at deployment seed 0. The evidence file gives discordances, camera/noise tests and per-shift clean comparisons. Steps count simulated rescue actions. ROHE is net additional OOD successes per proxy step. Train and Eval show peak allocated memory.}"]+end()
    lines+=start("Frozen policy and monitor audit on the 430 original sealed episodes. R and H-FPR are percentages. Alarm times are median environment steps among detected failures.","p3-frozen")
    rows=[]
    for f in FAMILY:
        d=t2["strata"][f]
        for j,m in enumerate(("dd","aci","elapsed","bridge")):
            q=d["monitors"][m]
            flat=lambda a:["--"]*4 if not a else [number(a["auroc"]),rate(a["recall"]["value"]),rate(a["h_fpr"]["value"]),number(a["median_t_star"],1)]
            rows.append([LABEL[f] if j==0 else "",d["sr"]["n"] if j==0 else "",rate(d["sr"]["value"]) if j==0 else "",
                         LABEL[m],number(q["t_cut"],1),*flat(q["full"]),*flat(q["same_window"])])
    lines+=panel("lrrl"+"r"*9,["Family","$n$","Base SR","Monitor","$T_{cut}$","AUC","R","H-FPR","$t^*$","Cut AUC","Cut R","Cut H-FPR","Cut $t^*$"],rows)
    lines+=[r"\par\smallskip\parbox{0.97\textwidth}{A dash indicates an undefined statistic. ACI uses $\gamma=0.015$. Elapsed-Time uses the pre-registered operating point from 69 healthy development episodes. Bridge-PCA uses the locked five-fold out-of-sample threshold.}"]+end()
    lines+=start("Low-shift sealed comparison. Each scene has 15 OOD holdouts, a deployment pool of 15 disjoint episodes and 30 common clean holdouts. Calls and steps concern deployment only.","p3-sanity")
    rows=[]
    for v,q in t3.items():
        c=q["arm_c"]
        label=v.split("_")[-2:]
        for arm in ("Base","GA"):
            control=arm=="Base"
            rows.append([" ".join(label),arm,0 if control else c["actual_k"],rate((q["base_sr"] if control else c["main"]["sr"])["value"]),
                 rate((q["base_clean_sr"] if control else c["clean"]["sr"])["value"]),0 if control else c["calls"],0 if control else c["human_steps"],
                 rate((q["base_monitor"] if control else c["main"]["monitors"]["dd"])["full"]["h_fpr"]["value"]),
                 "--" if control else number(c["main"]["vs_base"]["p_exact"])])
    lines+=panel("llrrrrrrr",["Scene","Policy","Actual $K$","OOD SR","Clean SR","Calls","Steps","H-FPR","$p$ vs Base"],rows)+end()
    return "\n".join(lines)+"\n"

def finish(p,frozen,audit):
    assert audit["differences"]==0
    from guard_adapt.v3.seal_v3 import SealV3
    assert SealV3.from_disk().sealed_hits==0
    from .simulator import registration
    registration()
    assert not list(OUT.rglob("samples-*.pkl.gz"))
    from .verify import verify
    independent=verify(p,frozen)
    from .sanity_report import publish as publish_sanity
    safety=publish_sanity(p,frozen)
    t1,t3=build_tables(p,frozen)
    t2=read(OUT/"p3_1_frozen_sealed_audit.json")
    assert t2["n_original"]==430 and len(t3)==4
    evidence={}
    for path in sorted(OUT.rglob("*.json")):
        if path.name in ("phase3_sealed_metrics.json","state.json","last_error.json","disk_samples.json"):
            continue
        evidence[str(path.relative_to(OUT))]=sha(path.read_bytes())
    precision=[]
    import torch,pickle
    for path in sorted(OUT.rglob("adapter-*.pkl")):
        with path.open("rb") as f:
            state=pickle.load(f)
        tensors=[t for pair in state["layers"].values() for t in pair]
        assert tensors and all(t.dtype==torch.bfloat16 and t.device.type=="cpu" for t in tensors)
        precision.append(dict(path=str(path.relative_to(OUT)),dtype="bfloat16",sha256=sha(path.read_bytes())))
    receipt=read(OUT/"UNSEAL_RECEIPT.json")
    assert receipt["protocol_sha256"]==sha((OUT/"phase3_protocol.json").read_bytes())
    metrics=dict(status="COMPLETE",protocol=p,unseal_receipt=receipt,unseal_receipt_sha256=evidence["UNSEAL_RECEIPT.json"],
                 audit_pre=read(OUT/"audit_pre.json"),audit_post=audit,independent_verification=independent,
                 unexpected_leakage_errors=independent["logged_unexpected_leakage_errors"],
                 coverage=dict(frozen=505,monitor_benchmark=430,sanity=4,main_streams=70,main_checkpoints=140),
                 table1=t1,table2=t2,table3=t3,sanity_safety_assessment=safety,
                 cells=[read(f) for f in sorted((OUT/"main").glob("*/*/*/stream.json"))],
                 evidence_sha256=evidence,adapters=precision,
                 source_sha256={f.name:sha(f.read_bytes()) for f in sorted(CODE.glob("*.py"))})
    write(OUT/"paper_tables.tex",latex(t1,t2,t3).encode())
    metrics["paper_tables_sha256"]=sha((OUT/"paper_tables.tex").read_bytes())
    write(OUT/"phase3_sealed_metrics.json",metrics)
    lines=["# GuardAdapt v3.1 阶段三封存终局评测","",
           f"505 局基座评测、4 条低偏移流、70 条持久化偏移流和 140 个主表检查点均已完成。30 个 Clean 初态跨 10 个任务，同一任务与种子配对。","",
           f"开封回执 SHA256 为 `{metrics['unseal_receipt_sha256']}`，协议 SHA256 为 `{receipt['protocol_sha256']}`。"
           f"受保护路径 {audit['paths']:,}，差异 {audit['differences']}，openpi 包 {audit['distributions']} 个，使用 452 字节存根及固定内容哈希。"
           f"运行期意外泄漏拒绝 0，BF16 适配器 {len(precision)} 个，临时样本清理完毕。审计时新增 {audit['allocated_GB']:.3f} GB，剩余 {audit['free_GB']:.2f} GB，总耗时 {audit['elapsed_s']/3600:.2f} 小时。","",
           "## Table 1 · 持久化相机与噪声","",
           "|方法|K|种子|Camera SR|Noise SR|OOD SR|Clean SR|代理步数|ROHE|更新秒|训练 / 评测 GiB|耗尽流|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,d in t1["by_run"].items():
        m,s,k=name.split("/")
        a=d["all"]
        def pct(q):
            return f"{rate(q['value'])}% [{rate(q['wilson95'][0])}, {rate(q['wilson95'][1])}]"
        lines.append("|"+"|".join([m,k,s,*[pct(d[f]["ood_sr"]) for f in ("camera","noise","all")],
            rate(a["clean_macro_sr"])+"%",str(a["proxy_steps"]),number(a["rohe"],4),number(a["update_seconds"],1),
            number(a["peak_training_GiB"],2)+" / "+number(a["peak_evaluation_GiB"],2),str(a["stream_exhausted"])])+"|")
    lines+=["","区间为各部署种子的 95% Wilson 区间。以下均值与样本标准差以三个独立部署种子计算。",""]
    for name,d in t1["arm_c_three_seeds"].items():
        lines.append(f"- {name} OOD SR {rate(d['mean'])} ± {rate(d['sample_sd'])}%，Clean SR {rate(d['clean_macro_mean'])} ± {rate(d['clean_macro_sample_sd'])}%。")
    lines+=["","|GuardAdapt 种子 / K|Camera p|Noise p|全体 OOD p|",
            "|---|---:|---:|---:|"]
    for t in (5,10):
        for seed in (0,1,2):
            d=t1["by_run"][f"GuardAdapt/s{seed}/k{t}"]
            pv=[f"{d[f]['vs_base']['p_exact']:.8g}" for f in ("camera","noise","all")]
            lines.append("|"+"|".join([f"{seed} / {t}",*pv])+"|")
    lines+=["","这些 p 值以各部署种子的逐局结果与同一冻结 Base 配对，使用精确双侧 McNemar 检验。"]
    lines+=["","### 主表监控与逐一配对","",
        "|方法 / 种子 / K|队列|窗口|AUROC|Recall %|H-FPR %|中位 t*|","|---|---|---|---:|---:|---:|---:|"]
    def monitor_rows(label,family,q):
        for w in ("full","same_window"):
            v=q[w] or {}
            lines.append("|"+"|".join([label,family,w,number(v.get("auroc")),rate(v.get("recall",{}).get("value")),
                       rate(v.get("h_fpr",{}).get("value")),number(v.get("median_t_star"),1)])+"|")
    for name,d in t1["by_run"].items():
        for f in ("camera","noise","all"):
            monitor_rows(name,f,d[f]["monitors"])
    lines+=["","|队列 / K|方法比较（seed 0）|获益 / 退化|精确双侧 McNemar p|","|---|---|---:|---:|"]
    for f,d in t1["pairwise_seed0"].items():
        for name,c in d.items():
            lines.append(f"|{f}|{name}|{c['gained']} / {c['lost']}|{c['p_exact']:.8g}|")
    lines+=["","Clean SR 对各偏移策略等权平均。逐偏移 Clean 配对、精确 p 值、Wilson 区间及各检查点实际更新数见 JSON 的 table1 和 cells。","",
            "## Table 2 · 430 局冻结监控","",
            "|队列 / Base SR|监控器|窗口|AUROC|Recall %|H-FPR %|中位 t*|","|---|---|---|---:|---:|---:|---:|"]
    for f in FAMILY:
        q=t2["strata"][f]
        for method,m in q["monitors"].items():
            monitor_rows(f"{LABEL[f]} ({q['sr']['count']}/{q['sr']['n']})",LABEL[method],m)
    lines+=["","InitState 80 局与 Layout 80 局用于基座和监控审计。初态偏移的真人救场适配留待第四阶段。Elapsed-Time 的报警点用同一 69 局健康开发数据按 α=0.15 的有限样本规则事前固定。缺少成功或失败时相应指标记为空。","",
            "## Table 3 · 60 局低偏移无害性检验","",
            "|变体|Base / Arm C OOD SR|Base / Arm C Clean SR|求助 / 部署局|代理步数|Base / Arm C H-FPR|实际 K|配对 p|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v,q in t3.items():
        c=q["arm_c"]
        lines.append("|"+"|".join([v,rate(q["base_sr"]["value"])+" / "+rate(c["main"]["sr"]["value"]),
           rate(q["base_clean_sr"]["value"])+" / "+rate(c["clean"]["sr"]["value"]),
           str(c["calls"])+" / "+str(c["n_stream"]),str(c["human_steps"]),rate(q["base_monitor"]["full"]["h_fpr"]["value"])+" / "+rate(c["main"]["monitors"]["dd"]["full"]["h_fpr"]["value"]),
           str(c["actual_k"]),number(c["main"]["vs_base"]["p_exact"])])+"|")
    fewer=[v.rsplit("/",1)[-1] for v in safety["shift"]["scenes_with_lower_sr"]]
    verdict="四个场景的 OOD 成功率均未下降。" if not fewer else "逐场景 OOD 零退化条件未满足。成功率下降的场景为 "+", ".join(fewer)+"。"
    lines+=["",verdict,f"低偏移部署求助 {safety['calls']}/{safety['deployed']} 局（{100*safety['help_rate']:.1f}%），共 {safety['proxy_steps']} 个代理步。每个场景的 H-FPR 见表。"]
    lines+=["","低偏移实验报告每组实际观测。小样本中相同的成功率不能单独证明统计等效。全部求助及代理步数均来自与阶段二同源的模拟救场代理。",""]
    write(OUT/"PHASE3_SEALED_SUMMARY.md","\n".join(lines).encode())
