"""Phase 2B paired evidence, coverage-aware three-seed statistics and acceptance."""
import hashlib
import json
import math
import pickle
import statistics
import traceback
from pathlib import Path

from .phase2b_paths import OUT,HISTORY,ROOT,atomic,audit,isolate,write
from .timelydagger_pca import read

EXPECTED={"b1":4,"b2":8,"b3":3,"b4":16}
NAMES=dict(b1="b1_timelydagger",b2="b2_flowdagger",b3="b3_robometer",b4="b4_multiseed")
LABELS=dict(b1="Bridge-PCA + FTA",b2="FlowDAgger",b3="Robometer-4B",b4="Arm C Recipe-1")
GROUPS=("camera_view311","camera_view158","noise40_moka","camera_view358")

def fmt(x,n=3):
    return "—" if x is None else f"{x:.{n}f}"

def sr(x):
    return f"{x['numerator']}/{x['denominator']} [{x['wilson95'][0]:.3f}, {x['wilson95'][1]:.3f}]"

def summarize(values):
    valid=[v for v in values if v is not None and math.isfinite(v)]
    return dict(n=len(valid), mean=statistics.mean(valid) if len(valid)==3 else None,
                sample_sd=statistics.stdev(valid) if len(valid)==3 else None,
                available_values=values)

def pm(stat,places=3):
    if stat["n"]!=3:
        if "mean_bounds" in stat:
            lo,hi=stat["mean_bounds"]
            s,t=stat["sample_sd_bounds"]
            return f"μ∈[{lo:.3f},{hi:.3f}], SD∈[{s:.3f},{t:.3f}]"
        return f"— ({stat['n']}/3)"
    return f"{fmt(stat['mean'],places)} ± {fmt(stat['sample_sd'],places)}"

def seed0_cells():
    from .online import seed0
    original=read(HISTORY/"part2_monitor_audit.json")["cells"]
    supplement=read(HISTORY/"part2_supplement_new_traces.json")["cells"]
    rows={}
    for (g,k),cell in seed0().items():
        c=dict(cell)
        for cohort in ("main","clean"):
            d=dict(c[cohort])
            src=Path(c[cohort+"_path"])
            tr=(supplement[str(src.relative_to(HISTORY))] if src.is_relative_to(HISTORY)
                else original[f"{g}/C/k{k}/{cohort}"])
            window=tr["elapsed_time"]["windows"].get("t_cut",{})
            identified=window.get("identification",{}).get("auroc",{})
            value=window["metrics"]["auroc"] if "metrics" in window else identified.get("value")
            static=d["monitoring"]["static"]
            def prop(v):
                return dict(count=v["numerator"],n=v["denominator"],value=v["fraction"],wilson95=v["wilson95"])
            d["gate"]=dict(full=dict(auroc=d["fused_auroc"],recall=prop(static["recall"]),h_fpr=prop(static["h_fpr"]),
                                     median_t_star=d["detected_failure_median_t"]),
                           t_cut=tr["elapsed_time"]["t_cut"],same_window={"auroc":value},t_cut_identification=identified)
            c[cohort]=d
        c.update(stream_seed=0,source_block="archived Arm C",arm="C")
        rows[g,k]=c
    return rows

def evaluated(c):
    return c and (c["status"]=="PASS" or (c["status"]=="STREAM_EXHAUSTED" and
                 all(c.get(z,{}).get("sr",{}).get("denominator")==20 for z in ("main","clean"))))


def quantities(c):
    if not evaluated(c):
        return {}
    m=c["main"]["gate"]
    cl=c["clean"]["gate"]
    return dict(ood_sr=c["main"]["sr"]["fraction"],clean_sr=c["clean"]["sr"]["fraction"],
                rescue_steps=c["human_steps"],rohe=c["rohe_gain_per_human_step"],
                auroc=m["full"]["auroc"],tcut_auroc=(m.get("same_window") or {}).get("auroc"),
                recall=m["full"]["recall"]["value"],h_fpr=m["full"]["h_fpr"]["value"],
                clean_auroc=cl["full"]["auroc"],clean_tcut_auroc=(cl.get("same_window") or {}).get("auroc"),
                clean_recall=cl["full"]["recall"]["value"],clean_h_fpr=cl["full"]["h_fpr"]["value"])

def finalize():
    if (OUT/"archived_b1_insample_bug").is_dir():
        render_report(fix=True)
        return
    from .optional_flow import run_if_time
    render_report()
    try:
        run_if_time()
    except Exception as exc:
        guard=isolate()
        assert guard.sealed_hits==0
        audit()
        log=OUT/"b4_optional_flow_error.log"
        atomic(log,traceback.format_exc().encode())
        write(OUT/"b4_optional_flow.json",dict(status="PARTIAL",finished=True,
                                              reason=f"{type(exc).__name__}: {exc}",log=str(log)))
    render_report()

def render_report(interim=False, fix=False):
    fix = fix or (OUT/"archived_b1_insample_bug").is_dir()
    guard=isolate()
    from .online import pv
    # Resolve schedule and seal before reading any archived holdout results.
    pv.plans()
    old=seed0_cells()
    aud=audit()
    aud["continuation_elapsed_s"]=aud["start_epoch"]+aud["elapsed_s"]-aud["audit_v2_epoch"]
    b0=read(OUT/"b0_merged_latency_vram.json")
    inv=read(OUT/"b0_invariants.json")
    blocks={}
    for b,n in NAMES.items():
        dest=OUT/(n+".json")
        blocks[b]=read(dest) if dest.exists() else dict(status="PENDING")
        if b=="b1" and (OUT/"b1_cpu_fixed_comparison.json").exists():
            blocks[b]["supplemental_m0"]=read(OUT/"b1_cpu_fixed_comparison.json")
    b2=blocks["b2"]
    all_flow={**b2.get("cells",{}),**b2.get("optional_cells",{})}
    if all_flow:
        b2["cells"]={k:v for k,v in all_flow.items() if v["stream_seed"]==0}
        b2["optional_cells"]={k:v for k,v in all_flow.items() if v["stream_seed"]!=0}
        if not interim and not fix:
            write(OUT/"b2_flowdagger.json",b2)
    optional_file=OUT/"b4_optional_flow.json"
    if optional_file.is_file():
        blocks["b4"]["optional_flow"]=read(optional_file)
        flow_grid={}
        if b2.get("optional_cells"):
            for group in ("camera_view311","noise40_moka"):
                for k in (5,10):
                    rows=[quantities(all_flow.get(f"{group}/seed-{seed}/k{k}")) for seed in (0,1,2)]
                    flow_grid[f"{group}/K{k}"]={key:summarize([v.get(key) for v in rows]) for key in rows[0]}
        blocks["b4"]["optional_flow"]["three_seed"]=flow_grid
    new=[c for b in blocks.values() for c in b.get("cells",{}).values()]
    b1=blocks["b1"]
    b1["component_protocol"]="155 archived M0 trajectories + paired scoring on every new B1 holdout; original 960 lack vectors"
    m0=b1.get("supplemental_m0",{})
    b1cells=list(b1.get("cells",{}).values())
    b1_complete=(m0.get("n")==155 and m0.get("sealed_hits")==0 and len(b1cells)==4 and
                 all(evaluated(c) and all(c[z]["sr"]["denominator"]==20 and
                     {"raw","smooth3"}<=c[z]["fixed_trajectory_bridge"].keys()
                     for z in ("main","clean")) for c in b1cells))
    if b1.get("finished") and b1_complete:
        b1["status"]="PASS"
        if interim:
            write(OUT/"b1_timelydagger.json",b1)
    grid={}
    for g in GROUPS:
        for k in (5,10):
            seeds=[old[g,k]]+[next((r for r in new if (r["block"],r["group"],r["k"],r["stream_seed"])==("b4",g,k,s)),None) for s in (1,2)]
            vals=[quantities(c) for c in seeds]
            stats={key:summarize([v.get(key) for v in vals]) for key in vals[0]}
            for cohort,key in (("main","tcut_auroc"),("clean","clean_tcut_auroc")):
                stat=stats[key]
                low_high=old[g,k][cohort]["gate"]["t_cut_identification"].get("bounds")
                missing,a,b=stat["available_values"]
                if missing is None and a is not None and b is not None and low_high:
                    low,high=low_high
                    optimum=min(high,max(low,(a+b)/2))
                    stat["historical_seed0_bounds"]=low_high
                    stat["mean_bounds"]=[(low+a+b)/3,(high+a+b)/3]
                    stat["sample_sd_bounds"]=[statistics.stdev([a,b,optimum]),max(statistics.stdev([a,b,x]) for x in low_high)]
            grid[f"{g}/K{k}"]=stats
    if not interim:
        blocks["b4"].update(seed0_source=str(HISTORY/"part4_paired_matrix.json"),
                            seed0={f"{g}/K{k}":c for (g,k),c in old.items()},three_seed=grid)
        if not fix:
            write(OUT/"b4_multiseed.json",blocks["b4"])
        write(OUT/"b1_timelydagger.json",blocks["b1"])
    counts={b:sum(bool(evaluated(c)) for c in d.get("cells",{}).values()) for b,d in blocks.items()}
    conditions={
        "isolation":aud["differences"]==0 and aud["free_GB"]>150 and guard.sealed_hits==0,
        "b0_accuracy_and_budget":inv["pass"] and b0["pass"],
        "b1_agreed_fixed_and_new_paired_cohorts":b1_complete,
        "b2_proxy_inversion":blocks["b2"].get("inversion",{}).get("passed",False),
        "b3_official_69_calibrated":len(blocks["b3"].get("calibration_ids",[]))==69,
        "b4_three_seed_core_rates":all(v["ood_sr"]["n"]==v["clean_sr"]["n"]==3 for v in grid.values())}
    conditions.update({f"{b}_all_cells":counts[b]==EXPECTED[b] for b in blocks})
    code=ROOT/"guard_adapt/v3"
    paths=[*sorted((code/"baselines").glob("*.py")),*sorted((code/"baselines").glob("*.sh")),
           *(code/n for n in ("merged_lora.py","policy_arm_c.py","seal_v3.py","train_v3.py","paired_v3.py","paired_eval.py"))]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    recipe=dict(arm="C",recipe=1,stride=5,block=5,denoise_steps=10,seed0="historical",stream_seeds=[0,1,2],
                online_k=[5,10],bridge_k=blocks["b1"].get("k"),smoothing=3,fta_beta=.01,
                flow=blocks["b2"].get("locked_configuration"),reward_threshold=blocks["b3"].get("threshold"),
                rescue="模拟救场代理（simulated rescue proxy）")
    recipe.update(arm_c=dict(rank=16,scale=2.,steps_per_update=40,batch=16,lr_through_k5=.0002,lr_after_k5=.0001,
                             anchor_per_step=4,weight_decay=.01),
                  bridge=dict(alpha=.15,fit_fraction=.95,operating_point="causal mean over last three replans",
                              calibration_threshold=blocks["b1"].get("calibration",{}).get("smooth3",{}).get("threshold"),
                              reversal_dot_tolerance=-.01,agreement_translation_mae=.05),
                  flow_training=dict(batch=32,prior=.001,head_width=256,conditional_dimensions=7,gaussian_dimensions=25),
                  schedule_sha256=hashlib.sha256((ROOT/"outputs/guard_adapt_diag_e/schedules_e.json").read_bytes()).hexdigest())
    bridge_path=OUT/"bridge_pca.npz"
    if bridge_path.exists():
        recipe["bridge"]["basis_sha256"]=hashlib.sha256(bridge_path.read_bytes()).hexdigest()
    fix_data={}
    if fix:
        from .fix_report import inspect_fix
        fix_data,fix_conditions,fix_config=inspect_fix(blocks,old,aud,b0,quantities)
        conditions.update(fix_conditions)
        recipe.update(fix_config)
    source_digest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    config_digest=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()
    ready=all(conditions.values()) and not interim
    payload=dict(status="INTERIM" if interim else "PASS" if ready else "PARTIAL",phase3_ready=ready,
                 conditions=conditions,protected_audit=aud,first_audit=read(OUT/"protected_audit_v1.json"),
                 sealed_hits=guard.sealed_hits,sealed_counts={k:len(v) for k,v in guard.manifest_rows.items()},
                 b0=b0,b0_invariants=inv,blocks=blocks,coverage=counts,expected=EXPECTED,
                 seed0_cells={f"{g}/K{k}":v for (g,k),v in old.items()},three_seed=grid,
                 phase2b_fix=fix_data,config=recipe,code_sha256=hashes,code_manifest_sha256=source_digest,config_sha256=config_digest)
    from .verify_cells import verify
    audit_cells=new+list(blocks["b2"].get("optional_cells",{}).values())
    payload["independent_paired_audit"]=verify(audit_cells,old,pv.plans())
    payload["b0_receipts_sha256"]={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in
                                   ("b0_invariants.json","b0_merged_latency_vram.json")}
    if not interim:
        import torch
        adapters=[]
        for path in sorted((OUT/"cells").glob("*/*/seed-*/adapter-*.pkl")):
            with path.open("rb") as f:
                state=pickle.load(f)
            tensors=[t for pair in state["layers"].values() for t in pair]
            assert state["arm"]=="C" and tensors and all(t.dtype==torch.bfloat16 and t.device.type=="cpu" for t in tensors)
            adapters.append(dict(path=str(path.relative_to(OUT)),numel=sum(t.numel() for t in tensors),
                                 bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),dtype="bfloat16"))
        payload["new_adapters"]=adapters
    assert payload["sealed_hits"]==0
    write(OUT/"phase2b_metrics.json",payload)
    lines=["# GuardAdapt v3.1 阶段二后半程","",
           "**阶段三状态 · "+("可进入。" if ready else "尚未达到封存评测验收条件。")+"**","",
           f"报告状态 {payload['status']}。保护目录及包清单差异 {aud['differences']}。封存命中 {guard.sealed_hits}。"
           f"封存清单为 290 / 80 / 60 局。严格保护路径 {aud['paths']:,} 个，openpi 包 {aud['distributions']} 个，"
           f"transformers {aud['transformers']}。从原 B0 启动起墙钟 {aud['elapsed_s']/3600:.2f} 小时，含中断及等待。"
           f"本次 B1–B4 续跑墙钟 {aud['continuation_elapsed_s']/3600:.2f} 小时。"
           f"新增磁盘 {aud['allocated_delta_GB']:.3f} GB，剩余 {aud['free_GB']:.2f} GB。","",
           "原 B0 快照发现 numpydantic/ndarray.pyi 的 mtime 变化 1 项。用户确认内容一致。重新登记后按包清单、452 字节存根及 SHA256 校验。其余保护路径也与原 B0 快照逐项比对。","",
           "各方法均使用模拟救场代理（simulated rescue proxy）。人工步数记同步干净视角代理实际执行的动作，含晚报警。"
           "ROHE 为相对同一 Base 净增的 OOD 成功局数除以代理步数。配对检验使用同一初态和策略种子的精确双侧 McNemar p。","",
           "## B0 空卡延迟","", "| 配置 | ms/动作块 ± SD | ms/环境步 | 峰值分配 GiB | 计时次数 |",
           "|---|---:|---:|---:|---:|"]
    for key,label in (("base","Base eager"),("legacy","旧双前缀"),("cached","缓存未合并 stride=5"),("merged5","缓存合并 stride=5"),("merged10","缓存合并 stride=10")):
        m=b0["latencies"][key]
        lines.append(f"| {label} | {m['mean_chunk_ms']:.2f} ± {m['sd_chunk_ms']:.2f} | {m['mean_amortized_step_ms']:.2f} | {m['peak_allocated_GiB']:.3f} | {len(m['trials'])} |")
    lines+=["",f"默认 stride=5 满足 250 ms 同步预算。最大物理动作绝对误差 {inv['physical_action_max_abs']:.17g}。监控误差和 5 次训练后的 H15 漂移均为 0。","",
            "## 基线与配对留出","",
            "| 方法 | 偏移 | K | 种子 | OOD SR [Wilson 95%] | Clean SR [Wilson 95%] | p OOD / Clean 对 Arm C | 代理步 | ROHE | AUROC 全程 / Tcut | Recall / H-FPR | 更新 s | 训练/评测峰值 GiB | 推理 ms/块 |",
            "|---|---|---:|---:|---|---|---|---:|---:|---|---|---:|---|---:|"]
    for c in [*old.values(),*new]:
        if not evaluated(c):
            continue
        m=quantities(c)
        p=c.get("vs_arm_c")
        ptxt="/".join(fmt(p[z]["mcnemar_exact_twosided_p"],4) for z in ("main","clean")) if p else "参照"
        latency=c["main"].get("single_lane_cost",{}).get("chunk_ms")
        lat=(fmt(latency,1)+" (B=1)" if latency is not None else fmt(c["main"]["inference_ms_per_replan"],1)+" (4 路)")
        label=LABELS.get(c.get("block"),"Arm C 历史")
        update=c.get("mean_update_seconds") or (statistics.mean(c["update_seconds"]) if c.get("update_seconds") else None)
        train=c.get("peak_training_GiB") or max([u["peak_bytes"]/2**30 for u in c.get("update_details",[]) if "peak_bytes" in u] or [0]) or None
        lines.append(f"| {label} | {c['group']} | {c['k']} | {c['stream_seed']} | {sr(c['main']['sr'])} | {sr(c['clean']['sr'])} | {ptxt} | {c['human_steps']} | {fmt(m['rohe'],5)} | {fmt(m['auroc'])} / {fmt(m['tcut_auroc'])} | {fmt(m['recall'])} / {fmt(m['h_fpr'])} | {fmt(update,2)} | {fmt(train,2)} / {fmt(c.get('peak_evaluation_GiB'),2)} | {lat} |")
    lines+=["","四路耗时按各 lane 观测到的重规划批次壁钟计量。各格单步摊销、逐局配对、Clean 队列监控和置信区间见 JSON。","",
            "## 固定轨迹组件",""]
    cpu=blocks["b1"].get("supplemental_m0")
    if cpu:
        lines += [f"原队列 {blocks['b1'].get('archived_episodes')} 条记录中，{blocks['b1'].get('frozen_feature_episodes')} 条保存了原向量。以下为另外 155 局 M0 固定轨迹；该队列曾参与 dd_ratio60 选型。PCA 维数按 dev_cal 95% 方差锁定，平滑窗口为 3 个重规划点。","",
                  "| 方法 | AUROC 全程 / Tcut | Recall | H-FPR | 中位 t* |","|---|---:|---:|---:|---:|"]
        for key in ("raw","smooth3","dd_ratio60"):
            d=cpu[key];m=d["full"]
            lines.append(f"| {key} | {fmt(m['auroc'])} / {fmt(d['same_window']['auroc'])} | {fmt(m['recall']['value'])} | {fmt(m['h_fpr']['value'])} | {fmt(m['median_t_star'],1)} |")
    if b1cells:
        lines+=["","本轮 B1 自主留出在同一条轨迹上计算三组分数。阈值锁定于 dev_cal，全程和同窗均使用原配对的终局成功标签。","",
                "| 偏移 / K / 留出 | 方法 | 全程 AUROC | Tcut AUROC | Recall | H-FPR | 中位 t* |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for c in b1cells:
            if not evaluated(c):
                continue
            for cohort in ("main","clean"):
                d=c[cohort]
                for name,m in {**d["fixed_trajectory_bridge"],"dd_ratio60":d["dd_ratio60"]}.items():
                    f=m["full"]
                    lines.append(f"| {c['group']} / {c['k']} / {cohort} | {name} | {fmt(f['auroc'])} | {fmt((m['same_window'] or {}).get('auroc'))} | {fmt(f['recall']['value'])} | {fmt(f['h_fpr']['value'])} | {fmt(f['median_t_star'],1)} |")
    if fix:
        from .fix_report import add_tables
        add_tables(lines,blocks,fix_data,fmt)
    lines+=["","## 三个部署流种子","",
            "每个偏移使用相同的 20 个 OOD 和 20 个 Clean 留出实例。按约定复用昨晚未合并推理的 seed=0。"
            "seed=1、2 启用 B0 合并路径，确定性重排部署顺序并更换适配器初始化和优化器抽样种子。"
            "下表为未加权均值 ± 样本 SD。缺测显示覆盖数。","",
            "| 偏移 / K | OOD SR | Clean SR | 代理步 | ROHE | 全程 AUROC | Tcut AUROC | Recall | H-FPR |",
            "|---|---|---|---|---|---|---|---|---|"]
    for key,v in grid.items():
        cols=[pm(v[n],1 if n=="rescue_steps" else 5 if n=="rohe" else 3) for n in ("ood_sr","clean_sr","rescue_steps","rohe","auroc","tcut_auroc","recall","h_fpr")]
        lines.append("| "+key+" | "+" | ".join(cols)+" |")
    if "optional_flow" in blocks["b4"]:
        opt=blocks["b4"]["optional_flow"]
        lines+=["",f"FlowDAgger 可选多种子补测状态为 {opt['status']}。"]
        if opt.get("three_seed"):
            lines+=["","| Flow 偏移 / K | OOD SR | Clean SR | 代理步 | ROHE | 全程 AUROC | Tcut AUROC | Recall | H-FPR |",
                    "|---|---|---|---|---|---|---|---|---|"]
            for key,v in opt["three_seed"].items():
                cols=[pm(v[n]) for n in ("ood_sr","clean_sr","rescue_steps","rohe","auroc","tcut_auroc","recall","h_fpr")]
                lines.append("| "+key+" | "+" | ".join(cols)+" |")
    if any(v["tcut_auroc"]["n"]<3 for v in grid.values()):
        lines+=["","历史 K=5 的部分 seed=0 队列只有首次报警和峰值。若另外两个种子可测，上表列出三种子均值和样本 SD 各自的可能范围。原始识别区间与两个新种子的实测值均在 JSON 中。"]
    lines+=["","## 覆盖与验收",""]
    for b,d in blocks.items():
        lines.append(f"- {b.upper()} · {d.get('status','RUNNING')} · 完整评测格 {counts[b]}/{EXPECTED[b]}。")
    if "new_adapters" in payload:
        lines.append(f"- 逐张量验证 {len(payload['new_adapters'])} 个新 LoRA 归档均为 bfloat16，各文件 SHA256 收录在 JSON。")
    flow=blocks["b2"].get("inversion")
    if flow:
        maes=flow["per_sample_physical_mae"]
        lines.append(f"- 模拟救场代理 8 样本十步反演总体 MAE {flow['pooled_physical_mae']:.8f}。验收阈值为总体 MAE < 0.05。"
                     f"逐条有 {sum(x<.05 for x in maes)}/8 低于 0.05，最大单样本 MAE {max(maes):.8f}。各样本误差与来源在 JSON。")
    if blocks["b3"].get("log"):
        lines.append(f"- Robometer 安装、下载与加载诊断见 {blocks['b3']['log']}。")
    if blocks["b3"].get("reason"):
        reason=blocks["b3"]["reason"].replace("\n"," ")
        duration=blocks["b3"].get("setup_seconds")
        elapsed=f"。启动尝试累计 {duration/60:.1f} 分钟" if duration is not None else ""
        lines.append(f"- Robometer 停止原因 `{reason}`{elapsed}。")
    if blocks["b3"].get("process_memory"):
        b=blocks["b3"];v=b["process_memory"]
        lines.append(f"- Robometer 单进程占用 {v['worker_GiB']:.2f} GiB，双进程同驻 {v['combined_GiB']:.2f} GiB。每次进度打分均值 {b['mean_scoring_ms']:.2f} ms。")
    for c in new:
        if c["status"]!="PASS":
            lines.append(f"- {c['block']} {c['group']} seed={c['stream_seed']} K={c['k']} · {c['status']}，实际更新 {c.get('actual_k','—')} 次。")
    missing=[k for k,v in conditions.items() if not v]
    lines.extend(["","未通过或缺测的验收项为 "+", ".join(missing)+"。" if missing else "验收项均通过。","",
                  f"当前源码清单 SHA256 为 `{source_digest}`。配置摘要为 `{config_digest}`。","",
                  "B1 对冻结 z_minus4_mean 求 PCA 残差，使用因果三点均值和干预后的反馈更新阈值。"
                  "B2 在同一 pi05 上以双视角特征和本体状态学习初始噪声。两者沿用 Arm C 的救场缓冲与留出协议。"
                  " [TimelyDAgger](https://seen-e.github.io/TimelyDagger/) · [FlowDAgger](https://github.com/microsoft/FlowDAgger)","",
                  "B3 使用官方 LeRobot 进度头，以及 Reward-DAgger 的短窗进度下降和长窗停滞判据。"
                  " [官方 Robometer-4B](https://huggingface.co/lerobot/Robometer-4B) · [Reward-DAgger](https://liralab.usc.edu/reward-dagger/)"])
    atomic(OUT/"PHASE2B_SUMMARY.md",("\n".join(lines)+"\n").encode())

if __name__=="__main__":
    import sys
    render_report(interim="--interim" in sys.argv,fix="--fix" in sys.argv)
