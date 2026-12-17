"""Adjudicate the complete paired Dev matrix; publish a release lock only on acceptance."""
from itertools import product
from statistics import mean,stdev

from .runtime import ROOT,OUT,configure,read,write,disk
from .stream import hashfile
from .b0_report import row
from guard_adapt.v3.monitor_v3 import GROUPS,mcnemar

MAIN=("Base","v3.1","TimelyDAgger-Fair","Elapsed-ArmC","v4.1")
ABL=("w/o E-Guard","w/o PV-Filter")
SANITY=("sanity_light","sanity_background")


def base_cell(group,seed,k):
    doc=read(OUT/"base"/group/"base.json")
    return dict(group=group,method="Base",seed=seed,target=k,actual_k=0,
                bill=dict(calls=0,human_steps=0,n_deploy=0),net_ood_episodes=0,rohe=None,
                cohorts={c:dict(episodes=rr,sr=mean(r["success"] for r in rr)) for c,rr in doc.items()})


def combine(cells):
    seeds=sorted({c["seed"] for c in cells})
    result={}
    for cohort in ("main","clean"):
        rates=[mean(c["cohorts"][cohort]["sr"] for c in cells if c["seed"]==s) for s in seeds]
        episodes=[r for c in cells for r in c["cohorts"][cohort]["episodes"]]
        result[cohort]=dict(successes=sum(r["success"] for r in episodes),n=len(episodes),mean=mean(rates),sample_sd=stdev(rates) if len(rates)>1 else None,by_seed=rates)
    for key in ("calls","human_steps"):
        result[key]=sum(c["bill"][key] for c in cells)
    result["pv_rejected_calls"]=sum(c["bill"].get("rejected_calls",0) for c in cells)
    result["cold_start_fallbacks"]=sum(c["bill"].get("fallbacks",0) for c in cells)
    result["pv_rejected_human_steps"]=sum(c.get("pv_rejected_human_steps",0) for c in cells)
    result["fallback_human_steps"]=sum(c.get("fallback_human_steps",0) for c in cells)
    gain=sum(c["net_ood_episodes"] for c in cells)
    result.update(net_ood_episodes=gain,rohe=gain/result["human_steps"] if result["human_steps"] else None,
                  achieved=sum(c["actual_k"]==c["target"] for c in cells),cells=len(cells))
    return result


def paired(a,b,cohort):
    x=a["cohorts"][cohort]["episodes"]
    y=b["cohorts"][cohort]["episodes"]
    assert len(x)==len(y)==20 and [(r["instance_id"],r["seed"]) for r in x]==[(r["instance_id"],r["seed"]) for r in y]
    return mcnemar([r["success"] for r in y],[r["success"] for r in x])


def budget_complete(cell, roster_size):
    actual, target = cell["actual_k"], cell["target"]
    deployed = cell["bill"]["n_deploy"]
    if not 0 <= actual <= target or not max(1, actual) <= deployed <= roster_size:
        return False
    if actual == target:
        return cell["status"] == "PASS"
    return deployed == roster_size and cell["status"] == "STREAM_EXHAUSTED"


def rohe_test(a,b):
    """One-sided exact paired method-label permutations across the 12 group/seed blocks."""
    def delta(positive,negative):
        def rate(rows):
            den=sum(r["bill"]["human_steps"] for r in rows)
            return sum(r["net_ood_episodes"] for r in rows)/den if den else None
        x,y=rate(positive),rate(negative)
        return x-y if x is not None and y is not None else None
    obs=delta(a,b)
    if obs is None:
        return dict(delta=None,p=None)
    n=extreme=0
    for flags in product((False,True),repeat=len(a)):
        x=[u if f else v for f,u,v in zip(flags,a,b)]
        y=[v if f else u for f,u,v in zip(flags,a,b)]
        d=delta(x,y)
        if d is None:
            return dict(delta=obs,p=None)
        n+=1
        extreme+=d>=obs-1e-14
    return dict(delta=obs,p=extreme/n,permutations=n)


def decision(version="v4.1"):
    current = version == "v4.2"
    members = (*MAIN[:-1], version)
    guard=configure()
    matrix=read(OUT/("v42_matrix.json" if current else "v41_matrix.json"))
    names=matrix["methods"]
    def cell(m,g,s,k):
        if m=="Base":
            return base_cell(g,s,k)
        x=read(OUT/"streams"/names[m]/g/f"seed-{s}"/f"k{k}/cell.json")
        assert x["group"]==g and x["seed"]==s and x["target"]==k and x["sealed_hits"]==0
        return x
    result=dict(version=version,configuration=matrix["configuration"],method_directories=names,ledger_pattern="streams/{method_directory}/{group}/seed-{seed}/stream-NNN.json",by_budget={},sanity={},checks={},inventory=read(OUT/("v42_inventory.json" if current else "inventory.json")),
                paired_test_protocol="Exact two-sided McNemar per group/seed/holdout. Repeated seed outcomes are not independent episodes.")
    result["phase_a"] = read(OUT/("b0_v42_cpu.json" if current else "b0_eguard_cpu.json"))
    result["phase_b"] = read(OUT/("phase_b_v42_seed0_gate.json" if current else "phase_b_seed0_gate.json"))
    result["holdout_check"] = read(OUT/"fast_eval_check.json")
    for k in (5,10):
        cells={m:[cell(m,g,s,k) for g in GROUPS for s in (0,1,2)] for m in members}
        methods={m:combine(c) for m,c in cells.items()}
        sub={m:{g:combine([c for c in cc if c["group"]==g]) for g in GROUPS} for m,cc in cells.items()}
        tests={m:[dict(group=a["group"],seed=a["seed"],**{q:paired(a,b,q) for q in ("main","clean")})
                  for a,b in zip(cells[version],cells[m],strict=True)] for m in members if m!=version}
        abl={m:combine([cell(m,g,0,k) for g in GROUPS]) for m in (version,*ABL)}
        effects={}
        for m in ABL:
            v,a=abl[version],abl[m]
            effects[m]=dict(ood_pp=100*(v["main"]["mean"]-a["main"]["mean"]),clean_pp=100*(v["clean"]["mean"]-a["clean"]["mean"]),
                            calls=v["calls"]-a["calls"],steps=v["human_steps"]-a["human_steps"],
                            rohe=v["rohe"]-a["rohe"] if v["rohe"] is not None and a["rohe"] is not None else None)
        schedule = {method:combine([read(OUT/"streams"/method/g/"seed-0"/f"k{k}/cell.json") for g in GROUPS])
                    for method in ("v4-original","v4-VS-1")}
        abl_pairs={m:{g:{q:paired(cell(version,g,0,k),cell(m,g,0,k),q) for q in ("main","clean")} for g in GROUPS} for m in ABL}
        test=rohe_test(cells[version],cells["v3.1"])
        exact_budget={}
        for m in members[1:-1]:
            pairs=[(a,b) for a,b in zip(cells[version],cells[m],strict=True) if a["actual_k"]==b["actual_k"]==k]
            exact_budget[m]=dict(n=len(pairs),pairs=[[a["group"],a["seed"]] for a,b in pairs],
                                 paired_ood_delta_pp=100*mean(a["cohorts"]["main"]["sr"]-b["cohorts"]["main"]["sr"] for a,b in pairs) if pairs else None)
        result["by_budget"][str(k)]=dict(methods=methods,legacy_schedule=schedule,by_group=sub,paired_mcnemar=tests,ablations=abl,
                                          ablation_mcnemar=abl_pairs,component_differences=effects,rohe_test=test,attained_comparisons=exact_budget)
        v4=methods[version]
        result["checks"][f"K{k} OOD SR strictly first"]=all(v4["main"]["successes"]*methods[m]["main"]["n"]>methods[m]["main"]["successes"]*v4["main"]["n"] for m in members if m!=version)
        completed = []
        for c in cells[version]:
            folder = OUT/"streams"/names[version]/c["group"]/f"seed-{c['seed']}"
            protocol = read(folder/"protocol.json")
            committed = read(folder/"stream.json")
            completed.append(committed["cells"][str(k)] == c and
                             budget_complete(c, len(protocol["roster"])))
        result["checks"][f"K{k} v4 protocol completed"] = len(completed) == 12 and all(completed)
        result["checks"][f"K{k} ROHE vs v3.1"]=test["p"] is not None and test["delta"]>0 and test["p"]<.05
        result["checks"][f"K{k} ROHE vs Timely"]=v4["rohe"] is not None and methods["TimelyDAgger-Fair"]["rohe"] is not None and v4["rohe"]>=methods["TimelyDAgger-Fair"]["rohe"]
        result["checks"][f"K{k} Clean drop within 3pp"]=methods["Base"]["clean"]["mean"]-v4["clean"]["mean"]<=.030000000001
    for group in SANITY:
        comparison={}
        reference=base_cell(group,0,5)
        comparison["Base"]=dict(calls=0,human_steps=0,n_deploy=0,actual_k=0,sr=reference["cohorts"]["main"]["sr"],call_rate=None,false_calls=0,healthy=0,h_fpr=None,rohe=None)
        trajectories={}
        for m in members[1:]:
            c=cell(m,group,0,5)
            folder=OUT/"streams"/names[m]/group/"seed-0"
            ledger=[read(p) for p in sorted(folder.glob("stream-*.json"))]
            assert len(ledger)==c["bill"]["n_deploy"]
            traj={(r["instance_id"],r["instance"]["seed"]):r for r in ledger}
            assert len(traj)==len(ledger)
            trajectories[m]=traj
            comp=c["bill"]
            comparison[m]=dict(**comp,actual_k=c["actual_k"],sr=c["cohorts"]["main"]["sr"],
                               call_rate=c["calls_per_deployment"],false_calls=c["false_calls"],healthy=c["healthy_shadow"],
                               h_fpr=c["false_calls"]/c["healthy_shadow"] if c["healthy_shadow"] else None,rohe=c["rohe"])
        a,b=trajectories["TimelyDAgger-Fair"],trajectories[version]
        common=sorted(a.keys()&b.keys())
        healthy=[key for key in common if a[key]["shadow_success"] and b[key]["shadow_success"]]
        for name,keys in (("paired_calls",common),("paired_false_calls_jointly_healthy",healthy)):
            comparison[name]=mcnemar([a[key]["called"] for key in keys],[b[key]["called"] for key in keys])
        v4,timely=comparison[version],comparison["TimelyDAgger-Fair"]
        for field,test in (("call_rate","paired_calls"),("h_fpr","paired_false_calls_jointly_healthy")):
            p=comparison[test]["p_exact"]
            result["checks"][group+" "+field]=all(r[field] is not None for r in (v4,timely)) and v4[field]<=.15 and v4[field]<timely[field] and p is not None and p<.05
        result["sanity"][group]=comparison
    tmp=[str(p.relative_to(OUT)) for pattern in ("samples-*.pkl.gz",".samples-*.pkl.gz.*.tmp") for p in OUT.rglob(pattern)]
    minimum=min(read(OUT/("v42_progress.json" if current else "progress.json"))["minimum_free_bytes"],disk())
    if (OUT/("v42_disk_samples.json" if current else "disk_samples.json")).exists():
        minimum=min(minimum,read(OUT/("v42_disk_samples.json" if current else "disk_samples.json"))["minimum_free_bytes"])
    result["resources"]=dict(sealed_hits=guard.sealed_hits,temporary_samples=tmp,minimum_free_bytes=minimum)
    result["checks"].update(sealed_hits_zero=guard.sealed_hits==0,no_sample_residue=not tmp,disk_above_150GB=minimum>150_000_000_000)
    result["verdict"]="PASS" if all(result["checks"].values()) else "FAIL"
    return result


def mds(result):
    version=result.get("version","v4.1")
    members=(*MAIN[:-1],version)
    def rate(v):
        return f"{v:.6f}" if v is not None else "—"
    lines=[f"# {result['verdict']} · GuardAdapt {version} 开发集决策","",
           "OOD 与 Clean SR 先在每个种子的四组内等权平均，再计算三个种子的均值与样本标准差。K 为有效更新目标；流耗尽时按末次实际权重评测，并计入目标预算表。Base 为同实例、同评测种子的自主对照。ROHE 使用配对 OOD 净增成功局数除以累计人工步数。K=5 与 K=10 共享部署前缀，两张成本表各自结算。",""]
    if version == "v4.2":
        lines += [f"主方法采用 {result['configuration']['cv']} 净增益早警、原始回撤分位、失败后调整灵敏度的在线 ACI、仅限首次更新前的冷启动准入和原版 Arm C + VelAnc。先前查看过同一批 155 局 Dev 回放，本轮将其作为开发回归核验。",""]
    else:
        lines += ["E3 曾在 155 局 Dev 核验中通过 4/6 项。查看该队列后固定 E2，其六项指标在同一队列复现。三种子主方法使用 E2、单标量在线 ACI、PV-Filter 以及原版 Arm C + VelAnc 更新。",""]
    for check,ok in result["checks"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'}　{check}")
    def metric(d):
        return f"{100*d['mean']:.2f} ± {100*d['sample_sd']:.2f}" if d["sample_sd"] is not None else f"{100*d['mean']:.2f}"
    for k,block in result["by_budget"].items():
        lines+=["",f"## K = {k}","", "| 方法 | OOD SR % | Clean SR % | calls | human_steps | 净增局数 | ROHE | 达到预算/流数 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m,v in block["methods"].items():
            lines.append(row([m,metric(v["main"]),metric(v["clean"]),v["calls"],v["human_steps"],v["net_ood_episodes"],rate(v["rohe"]),
                              "—" if m=="Base" else f"{v['achieved']}/{v['cells']}"]))
        v=block["methods"][version]
        lines+=["",f"v4 的总账包含 PV 拒收的 {v['pv_rejected_calls']} 次求助、{v['pv_rejected_human_steps']} 个代理步。冷启动回退 {v['cold_start_fallbacks']} 次，这些救场共计 {v['fallback_human_steps']} 步。"]
        lines+=["","严格同 K 的补充比较仅纳入两法均达到目标的组 × 种子。","",
                "| 对照 | 同 K 配对/12 | v4 的 OOD 差 pp |","|---|---:|---:|"]
        for m,v in block["attained_comparisons"].items():
            lines.append(row([m,f"{v['n']}/12",v["paired_ood_delta_pp"]]))
        lines+=["","| 组 | 方法 | OOD SR % | Clean SR % | calls | 人工步数 | ROHE |","|---|---|---:|---:|---:|---:|---:|"]
        for g in GROUPS:
            for m,groups in block["by_group"].items():
                v=groups[g]
                lines.append(row([g,m,metric(v["main"]),metric(v["clean"]),v["calls"],v["human_steps"],rate(v["rohe"])]))
        lines+=["","| v4 对照 | 组 | seed | OOD 得/失 | 双侧 p | Clean 得/失 | 双侧 p |","|---|---|---:|---:|---:|---:|---:|"]
        for m,tests in block["paired_mcnemar"].items():
            for x in tests:
                a,b=x["main"],x["clean"]
                lines.append(row([m,x["group"],x["seed"],f"{a['gained']}/{a['lost']}",f"{a['p_exact']:.8g}",
                                  f"{b['gained']}/{b['lost']}",f"{b['p_exact']:.8g}"]))
        stat=block["rohe_test"]
        lines+=["",f"ROHE 相对 v3.1 的单侧配对置换检验 p={stat['p']}，差值 {stat['delta']}。检验以组 × 部署种子交换方法标签。跨种子共享留出实例，显著性依赖区块可交换假设。","",
                "| seed 0 消融 | OOD SR % | Clean SR % | calls | 人工步数 | ROHE |","|---|---:|---:|---:|---:|---:|"]
        for m,v in block["ablations"].items():
            lines.append(row([m,metric(v["main"]),metric(v["clean"]),v["calls"],v["human_steps"],rate(v["rohe"])]))
        lines+=["","| 完整版减消融 | OOD 差 pp | Clean 差 pp | 求助数差 | 人工步数差 | ROHE 差 |","|---|---:|---:|---:|---:|---:|"]
        for m,v in block["component_differences"].items():
            lines.append(row([m,v["ood_pp"],v["clean_pp"],v["calls"],v["steps"],rate(v["rohe"])]))
        lines += ["","| 历史 M3 + ACI + PV 更新调度 | OOD SR | Clean SR | calls | 人工步数 | ROHE |",
                  "|---|---:|---:|---:|---:|---:|"]
        for m,v in block["legacy_schedule"].items():
            lines.append(row([m,metric(v["main"]),metric(v["clean"]),v["calls"],v["human_steps"],rate(v["rohe"])]))
    lines+=["","## 低偏移组","","报警流的同策略自主重跑仅用于确认健康分母，反馈和梯度更新均只使用部署时可观察证据。配对检验使用两法共同经历的实例。误报检验进一步要求两条自主重跑均成功。","",
            "| 组 | 方法 | 实际 K | 低偏移 SR | calls/部署局 | 求助率 | 误报/健康 | H-FPR | 人工步数 | ROHE |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g,comparison in result["sanity"].items():
        for m in members:
            v=comparison[m]
            lines.append(row([g,m,v["actual_k"],v["sr"],f"{v['calls']}/{v['n_deploy']}",v["call_rate"],f"{v['false_calls']}/{v['healthy']}",v["h_fpr"],v["human_steps"],rate(v["rohe"])]))
    lines+=["","| 组 | 两法共同实例检验 | n | v4 新增报警 | v4 减少报警 | 精确双侧 p |","|---|---|---:|---:|---:|---:|"]
    for group,comparison in result["sanity"].items():
        for name in ("paired_calls","paired_false_calls_jointly_healthy"):
            p=comparison[name]
            lines.append(row([group,name,p["n_pairs"],p["gained"],p["lost"],f"{p['p_exact']:.8g}" if p["p_exact"] is not None else None]))
    lines+=["","## 封存 v2 静态候选池","","清单中出现过的变体整项排除，包含预留与已计划变体。分母只计 libero_10。","",
            "| 类别 | 目录变体 | 剩余变体 | 覆盖基础任务 |","|---|---:|---:|---:|"]
    for category,v in result["inventory"]["rows"].items():
        lines.append(row([category,v["published"],v["count"],v["base_tasks"]]))
    noise=result["inventory"]["rows"]["Sensor Noise"]
    for level,count in noise["by_difficulty"].items():
        lines.append(row([f"Sensor Noise · D{level}","—",count,noise["base_tasks_by_difficulty"][level]]))
    supplemental=result["inventory"]["supplemental"]
    for label,key in (("Camera D5 · 不在旧协议任何仿真队列中","camera_d5_outside_all_evaluation_rosters"),
                      ("Camera D5 · 已列名且不在旧相机适配折中","camera_d5_outside_phase3_camera_folds"),
                      ("Camera D4 · 未在历史清单中列名","camera_d4_absent_from_historical_manifests")):
        rec=supplemental[key]
        lines.append(row([label,"—",rec["count"],rec["base_tasks"]]))
    lines+=["","D5 的两行分别覆盖旧协议全部仿真队列和相机适配折。旧驱动对 original + extra 的全部实例运行冻结基座评测。统计仅使用协议与目录元数据。"]
    r=result["resources"]
    lines+=["",f"SealV3 命中 {r['sealed_hits']}，临时样本残留 {len(r['temporary_samples'])}，实测最低可用磁盘 {r['minimum_free_bytes']/1e9:.3f} GB。"]
    return "\n".join(lines)+"\n"


def main(version="v4.1"):
    current=version=="v4.2"
    lock_path=OUT/"guardadapt_v4_dev_lock.json"
    if lock_path.is_file():
        locked=read(lock_path)
        for name,expected in (locked["sources"] | locked["base_implementation_sha256"]).items():
            assert hashfile(ROOT/name)==expected, name
        for name,expected in locked["evidence_sha256"].items():
            assert hashfile(OUT/name)==expected, name
        assert configure().sealed_hits==0
        return
    result=decision(version)
    from .ledger_audit import verify as verify_bills
    result["ledger_audit"]=verify_bills("v42_ledger_audit.json" if current else "ledger_audit.json")
    write(OUT/"dev_v4_metrics.json",result)
    write(OUT/"DEV_V4_DECISION_REPORT.md",mds(result))
    src=ROOT/"guard_adapt/v4"
    tests=dict(cpu=read(OUT/"cpu_invariants.json"),real_model=read(OUT/("runtime/v42_model_check/b0_invariants.json" if current else "b0_invariants.json")))
    assert all(v=="PASS" for v in tests["cpu"].values()) and tests["real_model"]["pass"]
    cal=read(OUT/("b0_v42_calibration.json" if current else "b0_eguard_calibration.json"))
    representative_stream=read(OUT/"streams"/version/"camera_view311/seed-2/stream.json")
    n_params=representative_stream["trainable_adapter_parameters"]
    assert 9_430_000<n_params<9_450_000
    candidate=OUT/"representative.bf16.pkl"
    accepted=result["verdict"]=="PASS"
    if not candidate.exists():
        raise RuntimeError("Missing representative CPU bf16 adapter")
    dependencies=("guard_adapt/v3/phase3/run.sh","guard_adapt/v3/merged_lora.py","guard_adapt/v3/train_v3.py",
                  "guard_adapt/v3/policy_arm_c.py","guard_adapt/v3/monitor_v3.py","guard_adapt/v3/seal_v3.py",
                  "guard_adapt/v3/paired_eval.py","guard_adapt/v3/paired_v3.py","guard_adapt/v3/sim_v3.py",
                  "guard_adapt/v3/phase3_fair/timelydagger_fair.py","guard_adapt/v3/baselines/timelydagger_pca.py",
                  "guard_adapt/gate0a_v2.py","guard_adapt/env_loader.py","guard_adapt/diag_lora.py","guard_adapt/model.py")
    receipts=("DEV_V4_DECISION_REPORT.md","dev_v4_metrics.json","B0_EGUARD_CPU.md","b0_eguard_cpu.json",
              "b0_eguard_selection.json","b0_eguard_calibration.json","b0_eguard_selection_e3_v1.json",
              "b0_eguard_calibration_e3_v1.json","b0_eguard_cpu_e3_v1.json","B0_EGUARD_CPU_E3_V1.md",
              "fast_eval_check.json","v41_configuration.json","v41_source_manifest.json","v41_matrix.json",
              "PHASE_B_SEED0_GATE.md","phase_b_seed0_gate.json","inventory.json","ledger_audit.json",
              "b0_invariants.json","v41_invariants.xml","representative.bf16.pkl")
    if current:
        receipts=("DEV_V4_DECISION_REPORT.md","dev_v4_metrics.json","B0_V42_CPU.md","b0_v42_cpu.json",
                  "b0_v42_selection.json","b0_v42_calibration.json","fast_eval_check.json","v42_configuration.json",
                  "v42_source_manifest.json","v42_matrix.json","PHASE_B_V42_SEED0_GATE.md","phase_b_v42_seed0_gate.json",
                  "v42_inventory.json","v42_ledger_audit.json","runtime/v42_model_check/b0_invariants.json",
                  "v42_invariants.xml","representative.bf16.pkl")
    selected=cal["selected"] if current else "E2"
    assert tests["real_model"]["hidden15_drift"] == 0 and configure().sealed_hits == 0
    write(OUT/"guardadapt_v4_dev_lock.json",dict(status="LOCKED" if accepted else "NO_GO",verdict=result["verdict"],
          sources={str(p.relative_to(ROOT)):hashfile(p) for p in sorted(src.rglob("*.py"))},
          base_implementation_sha256={name:hashfile(ROOT/name) for name in dependencies},
          evidence_sha256={name:hashfile(OUT/name) for name in receipts},
          frozen_configuration=result["configuration"],monitor_calibration=cal,
          hyperparameters=dict(deployment=dict(cadence=5,horizon=520,handback="dynamic",minimum_takeover=20,recovery_over_pre_takeover_peak=.08,max_proxy_steps=120,fixed_diagnostic_steps=60,targets=[5,10],sanity_cap=5),
            monitor=dict(selected=selected, params=cal["params"], reference=cal[selected]["reference"], tau=cal[selected]["tau"],
                         fusion="maximum of uncompressed drawdown and quantile-matched rolling net-gain deficit" if current else "maximum of two episode-peak midrank CDFs", alarm="strictly greater than threshold"),
            ACI=(dict(alpha0=.15,gamma=.015,failed_episode_increment=.025,limits=[.05,.35]) if current else dict(alpha0=.15,gamma=.015,gamma_miss=.015,limits=[.05,.30])),
            pv=(dict(min_progress=.03,prior_rejections=2,cold_start_k=0,min_gain=.02,min_length=10,verified_terminal_segments_eligible=True) if current else dict(min_progress=.03,cold_start_after=2,last_segment_if_no_gain=5,verified_terminal_segments_eligible=True)),
            vs=dict(schedule="original",optimizer_steps=40),
            base=dict(arm="C",trainable_parameters=n_params,recipe=1,method="VelAnc",LoRA_rank=16,LoRA_scale=2.0,optimizer="AdamW",weight_decay=.01,clip_norm=1.0,merged_bf16=True),timely_beta=.01,elapsed_step=337),
          representative=dict(path=candidate.name,group="camera_view311",seed=2,actual_k=representative_stream["actual_k"],dtype="CPU bfloat16"),
          representative_sha256=hashfile(candidate),tests=tests,sealed_hits=configure().sealed_hits))
    print(result["verdict"],result["checks"])

if __name__=="__main__":
    main()
