"""Chinese acceptance tables from persisted measurements, with explicit missing evidence."""
from __future__ import annotations

import math

GROUPS = ("camera_view311", "camera_view158", "noise40_moka", "camera_view358")
MODES = (("static", "静态"), ("aci_0.01", "ACI 0.01"), ("aci_0.015", "ACI 0.015"))
NA = "—"


def n(x, digits=3):
    if x is None or not isinstance(x, (float, int)) or not math.isfinite(x):
        return NA
    return f"{x:.{digits}f}"


def pval(x):
    if x is None:
        return NA
    return f"{x:.4g}"


def _esc(x):
    return str(x if x is not None else NA).replace("|", "&#124;").replace("\n", " ")


def table(header, rows):
    rows = list(rows)
    if not rows:
        return ["", "此项尚无已提交的配对结果。", ""]
    return ["", "| " + " | ".join(map(_esc, header)) + " |", "|" + "|".join(["---"] * len(header)) + "|",
            *("| " + " | ".join(map(_esc, row)) + " |" for row in rows), ""]


def pr(r):
    if not r:
        return NA
    count, den = r.get("numerator", r.get("count")), r.get("denominator", r.get("n"))
    if count is None and r.get("count_bounds"):
        lo, hi = r["count_bounds"]
        if lo != hi:
            return f"{lo}–{hi}/{den}" if den else NA
        count = lo
    if not den or count is None:
        return f"{NA}（0 局）" if den == 0 else NA
    ci = r.get("wilson95")
    val = f"{count}/{den} · {100 * count / den:.1f}%"
    return f"{val} [{100*ci[0]:.1f}, {100*ci[1]:.1f}]" if ci else val


def auc(metric):
    if not isinstance(metric, dict):
        return n(metric)
    if metric.get("value") is not None:
        return n(metric["value"])
    b = metric.get("bounds")
    return f"[{n(b[0])}, {n(b[1])}]" if b else NA


def val(d, keys, default=None):
    for key in keys.split("."):
        if not isinstance(d, dict) or key not in d:
            return default
        d = d[key]
    return d


def pair(r):
    if not r:
        return NA
    return f"{r['wins']}/{r['losses']} · {pval(r['mcnemar_exact_twosided_p'])}"


def recipe_or_method(c):
    return c.get("label", c.get("arm", NA))


def _row_name(c):
    return f"{c.get('group',NA)} · {recipe_or_method(c)} · {c.get('k',NA)}"


def _cells_in(obj):
    """Read the canonical paired cell wherever the producer groups it in a part."""
    if isinstance(obj, dict):
        if {"group", "k", "arm", "label"}.issubset(obj) and "status" in obj:
            yield obj
        else:
            for v in obj.values():
                yield from _cells_in(v)
    if isinstance(obj, list):
        for e in obj:
            yield from _cells_in(e)


def unique_cells(obj):
    cells = {}
    for c in _cells_in(obj):
        cells[(c["group"], c["label"], c["k"])] = c
    return list(cells.values())


def monitoring(lines, labeled):
    rows = []
    for label, cohorts in labeled:
        for cohort, summary in cohorts:
            if not summary:
                continue
            for key, mode in MODES:
                s = summary.get("monitoring", {}).get(key, {})
                rows.append([label, cohort, mode, n(summary.get("fused_auroc")), n(summary.get("probe_auroc")),
                             pr(s.get("recall")), pr(s.get("h_fpr")),
                             n(summary.get("detected_failure_median_t"), 1) if key == "static" else NA])
    lines.extend(table(["单元", "队列", "报警规则", "融合 AUROC", "探针 AUROC", "失败 Recall · 95% CI",
                        "健康 H-FPR · 95% CI", "静态失败中位 t*"], rows))


def performance(lines, cells):
    perf, labor, labels = [], [], []
    for c in cells:
        name = _row_name(c)
        if c.get("status") != "PASS":
            reason = c.get("reason", NA)
            if reason == "distinct nonsealed stream exhausted":
                reason = "固定的非封存流初态已用完"
            actual_k = c.get("actual_k")
            perf.append([name, c.get("status", "WARN"), NA, f"实际 K={n(actual_k, 0)}", reason, NA, NA, NA, NA])
            if "human_steps" in c:
                durations = c.get("update_seconds", [])
                steps = c["human_steps"]
                excluded = c.get("excluded_late_human_steps")
                labor.append([name, c.get("stream_length"), c.get("human_calls"), steps,
                              c.get("late_fragments"), excluded, steps - excluded if excluded is not None else None,
                              actual_k, NA, " / ".join(n(t, 2) for t in durations) or NA,
                              n(sum(durations), 2) if durations else NA])
            continue
        main, clean = c["main"], c["clean"]
        source={"paired historical":"历史配对", "new autonomous evaluations":"本次实测"}.get(c.get("source"),c.get("source",NA))
        perf.append([name, c.get("status"), source, pr(main.get("sr")), pr(clean.get("sr")),
                     pair(val(c, "vs_base.main")), pair(val(c, "vs_base.clean")),
                     n(main.get("inference_ms_per_env_step_amortized"), 2),
                     n(clean.get("inference_ms_per_env_step_amortized"), 2)])
        labor.append([name, c.get("n_stream"), c.get("human_calls"), c.get("human_steps"),
                      c.get("late_fragments"), c.get("excluded_late_human_steps"), c.get("effective_human_samples"),
                      c.get("k"), n(c.get("rohe_gain_per_human_step"), 5),
                      " / ".join(n(t, 2) for t in c.get("update_seconds", [])) or NA, n(c.get("update_seconds_total"), 2)])
        labels.append((name, (("OOD", main), ("干净", clean))))
    lines += table(["偏移 · 配方/臂 · K", "状态", "留出证据", "OOD SR · 95% CI", "Clean SR · 95% CI",
                    "OOD 胜/负 · p", "Clean 胜/负 · p", "OOD ms/环境步", "Clean ms/环境步"], perf)
    if labor:
        lines += ["**人工与更新时间总账**"]
        lines += table(["单元", "流长度", "求助", "人工总步", "晚报警", "被清洗步", "有效训练步", "有效 K",
                        "ROHE（局/人工步）", "每次更新 s", "累计 s"], labor)
        lines += ["**监控结果**"]
        monitoring(lines, labels)


def _part1(lines, parts, pytest):
    inv = parts.get("part1_invariant_details", {})
    bench = parts.get("part1_latency_vram", {})
    lines += ["## Part 1 · 缓存旁路与实测成本", ""]
    if pytest:
        lines.append(f"pytest 共 {pytest.get('tests',0)} 项，失败 {pytest.get('failures',0)} 项，错误 {pytest.get('errors',0)} 项，跳过 {pytest.get('skipped',0)} 项。")
    rows = []
    for arm in ("C", "D"):
        record = inv.get("arm_" + arm)
        if not record:
            continue
        d = record["measured"]
        fmt_err = lambda x: f"{x:.7g}" if x is not None else NA
        rows.append([arm, val(record, "real_update.optimizer_steps"), fmt_err(d.get("physical_action_max_abs")),
                     fmt_err(d.get("feature_max_abs")), fmt_err(d.get("raw_hidden15_drift")), fmt_err(d.get("trained_action_change")),
                     record.get("tower_calls"), record.get("held_observations")])
    lines += table(["臂（旁路开）", "实训步", "新旧动作最大误差", "新旧监控特征最大误差", "H15 相对冻结基座漂移",
                    "适配动作变化", "视觉塔调用/批", "配对观测"], rows)
    bit = inv.get("one_bit_feedback")
    if bit:
        lines += ["人工 1-bit 反馈已实测。救回成功跳过更新，自主无报警成功记 0，人工确认误报记 1。", ""]
    rows = []
    for k, b in bench.get("latencies", {}).items():
        error = b.get("reason", "")
        rows.append([k, b.get("status"), len(b.get("trials", [])) or NA,
                     f"{n(b.get('mean_chunk_ms'),2)} ± {n(b.get('sd_chunk_ms'),2)}" if b.get("trials") else NA,
                     f"{n(b.get('mean_amortized_step_ms'),2)} ± {n(b.get('sd_amortized_step_ms'),2)}" if b.get("trials") else NA,
                     n(b.get("peak_allocated_GiB"), 2), {True: "空卡", False: "共享或未核实"}.get(b.get("idle_gpu_at_boundaries"), NA),
                     (error.splitlines()[0][:300] if error else NA)])
    lines += table(["配置", "状态", "独立计时次数", "每五步动作块 ms ± SD", "每环境步 ms ± SD", "峰值分配 GiB",
                    "计时边界 GPU", "编译回退原因"], rows)
    u = bench.get("update")
    if u:
        lines += table(["训练步×批量", "壁钟 s", "峰值分配 GiB", "可训练参数", "bf16 张量 B", "fp32 张量 B",
                        "bf16 归档 B", "fp32 归档 B", "GPU"],
                       [[f"{u['steps']}×{u.get('effective_batch_size', 16)}", n(u.get('seconds'), 2), n(u.get("peak_allocated_GiB"), 2),
                         u.get("trainable_parameters"), u.get("bf16_tensor_bytes"), u.get("fp32_tensor_bytes"),
                         u.get("bf16_adapter_pickle_bytes"), u.get("fp32_adapter_pickle_bytes"),
                         "空卡" if u.get("idle_gpu_at_boundaries") else "共享或未核实"]])
    if bench:
        lines += ["推理测试按同一组输入取五次双块均值和样本标准差。stride 10 含一次有监控及一次无监控的五步重规划。", ""]


def _audit_detail(lines, audit):
    out = []
    strata = []
    windows = []
    for key, c in audit.get("cells", {}).items():
        name = f"{c['group']} · {c['arm']} · {c['cohort']}"
        o = c["discrete_stride5"]
        elapsed = c["elapsed_time"]
        sc, st = c["smooth_cdf"], c["stride10"]
        s1 = sc.get("metrics") or sc.get("identification", {})
        s10 = st.get("metrics") or st.get("identification", {})
        for k, mode in MODES:
            om, sm, tm = (b.get("modes", {}).get(k, {}) for b in (o, s1, s10))
            out.append([name, mode, pr(om.get("recall")), pr(om.get("h_fpr")), pr(sm.get("recall")), pr(sm.get("h_fpr")),
                        pr(tm.get("recall")), pr(tm.get("h_fpr")), n(om.get("median_failure_trigger_step"), 1),
                        n(tm.get("median_failure_trigger_step"), 1)])
        windows.append([name, c["n"], c["trace_count"], n(elapsed.get("time_only_full_auroc")), n(elapsed.get("dd_ratio60_full_auroc")),
                        n(elapsed.get("t_cut"), 1), *[auc(w.get("metrics", w.get("identification", {})).get("auroc"))
                                                      for w in (elapsed["windows"].get("t_cut",{}), elapsed["windows"].get("t_cut_plus_50",{}))],
                        auc(s1.get("auroc")), auc(s10.get("auroc"))])
        if c["arm"] == "Base/k0" and c["cohort"] == "main":
            strata.append([c["group"], c["n"], n(elapsed.get("time_only_full_auroc")), n(o["auroc"]),
                           auc(s1.get("auroc")), auc(s10.get("auroc")), n(elapsed.get("t_cut"), 1)])
    lines += table(["冻结 Base · OOD", "局数", "仅步数 AUROC", "原 CDF AUROC", "连续 CDF AUROC", "10 步抽样 AUROC", "Tcut"], strata)
    return windows, out


def _part2(lines, parts):
    a = parts.get("part2_monitor_audit")
    lines += ["## Part 2 · CDF、经过时间与降频的 CPU 审计", ""]
    if not a:
        lines.append("历史队列审计尚未落盘。")
        return []
    cells = a.get("cells", {})
    lines += [f"已审计 {len(cells)}/{a.get('expected_cells',NA)} 个队列。具有完整五步通道时间序列的队列共 "
              f"{sum(c.get('trace_count')==c.get('n') for c in cells.values())} 个。每个队列独立按原排程顺序运行 ACI。", ""]
    if a.get("limitation"):
        lines += [a["limitation"] + " 两端相等时可识别点值，其余方括号给可行范围。识别范围与抽样置信区间分别列示。", ""]
    windows, ops = _audit_detail(lines, a)
    lines += ["成功局中位终止步确定各组截断点。统一窗口只纳入终止前且早于截断点的重规划。原曲线每隔一个重规划取样得到 10 步结果。", ""]
    appendix = ["## 附表 · 全部历史队列的 CPU 审计", ""]
    appendix += table(["偏移 · 臂/K · 队列", "局数", "完整时序局数", "仅步数 AUROC", "全程 AUROC", "Tcut", "同窗 AUROC",
                       "Tcut+50 AUROC", "连续 CDF AUROC", "10 步 AUROC"], windows)
    appendix += table(["队列", "规则", "5 步 Recall", "5 步 H-FPR", "连续 Recall", "连续 H-FPR", "10 步 Recall",
                       "10 步 H-FPR", "5 步失败中位 t*", "10 步失败中位 t*"], ops)
    return appendix


def _supplement(lines, parts):
    sup=parts.get("part2_supplement_new_traces")
    if not sup:
        return []
    lines += ["**本次新采集轨迹的独立补充检验**", "",
              f"已核验 {sup.get('unique_cohorts',len(sup.get('cells',{})))} 个新队列，覆盖 "
              f"{sup.get('episode_records',0)} 条留出记录、{len(sup.get('groups',[]))} 组偏移。"
              "同一初态可被不同适配器重复评测，因此记录数不代表独立初态数。"]
    if sup.get("reason"):
        lines += [f"补充复核异常为 {sup['reason'].strip().splitlines()[-1]}。"]
    cells=list(sup.get("cells",{}).values())
    overview=[]
    for c in cells:
        if c["cohort"]!="main":
            continue
        co=c["elapsed_time"]
        partial=[n(co["windows"].get(k,{}).get("metrics",{}).get("auroc")) for k in ("t_cut","t_cut_plus_50")]
        movement=c["rebuilt_stride10"]["static_trigger_movements"]["failed"]
        overview.append([f"{c['group']} · {c['label']} · {c['k']}", n(c["discrete_stride5"]["auroc"]),
                         n(c["smooth_cdf"]["metrics"]["auroc"]),n(co["time_only_full_auroc"]),n(co["t_cut"],1),*partial,
                         n(c["stride10"]["metrics"]["auroc"]), n(c["rebuilt_stride10"]["metrics"]["auroc"]),
                         str(movement["earlier"])+"/"+str(movement["later"])+"/"+str(movement["missed"])])
    lines += table(["OOD 新测臂 · K","5 步 AUROC","平滑 AUROC","仅步数 AUROC","Tcut","同窗 AUROC","Tcut+50 AUROC",
                    "10 步抽样 AUROC","10 步重算 AUROC","重算失败早/迟/漏"], overview)
    main=[c for c in cells if c["cohort"]=="main"]
    auc_deltas=[c["smooth_cdf"]["metrics"]["auroc"]-c["discrete_stride5"]["auroc"] for c in main
                if c["discrete_stride5"]["auroc"] is not None]
    window_deltas=[c["elapsed_time"]["windows"]["t_cut"]["metrics"]["auroc"]-c["discrete_stride5"]["auroc"] for c in main
                   if c["discrete_stride5"]["auroc"] is not None and "t_cut" in c["elapsed_time"]["windows"]]
    recalls=[(c["discrete_stride5"]["modes"]["static"]["recall"]["count"],
              c["stride10"]["metrics"]["modes"]["static"]["recall"]["count"],
              c["rebuilt_stride10"]["metrics"]["modes"]["static"]["recall"]["count"])
             for c in main if c["discrete_stride5"]["modes"]["static"]["recall"]["n"]]
    if auc_deltas:
        lines += [f"在同时含失败与成功的 {len(auc_deltas)} 个新 OOD 队列中，平滑插值相对原 CDF 的 AUROC 差值介于 "
                  f"{min(auc_deltas):+.3f} 与 {max(auc_deltas):+.3f}。", ""]
    if window_deltas:
        lines += [f"截至成功中位步的同窗 AUROC 相对全程的差值介于 {min(window_deltas):+.3f} 与 {max(window_deltas):+.3f}，"
                  f"其中 {sum(x<0 for x in window_deltas)}/{len(window_deltas)} 个队列下降。这项比较保留提前终止的成功局。"
                  "另见 JSON 中仅保留活跃至截断点的 at_risk 子集。", ""]
    if recalls:
        lines += [f"在 {len(recalls)} 个含失败的新 OOD 队列中，静态阈值下仅抽样使 {sum(b<a for a,b,c in recalls)} 个队列少检出失败。"
                  f"按十步公开输入重算使 {sum(c<a for a,b,c in recalls)} 个队列少检出、{sum(c>a for a,b,c in recalls)} 个队列多检出。"
                  "同一批次中未观察到差别不能证明非劣效。", ""]
    lines += [sup.get("cadence",""),"抽样沿用原峰值，首次静态报警只能持平、延后或消失。重算会改变通道值，故逐类报告提早、推迟和漏报。"
              "上述结论适用于已测适配器和初态。", ""]
    rows=[]
    for c in cells:
        unit=f"{c['group']} · {c['label']} · K{c['k']} · {c['cohort']}"
        routines=[
            ("原 CDF，5 步",c["discrete_stride5"],{}),
            ("连续 CDF，5 步",c["smooth_cdf"]["metrics"],c["smooth_cdf"]["paired_vs_discrete"]),
            ("5 步分数隔点抽样",c["stride10"]["metrics"],c["stride10"]["paired_vs_five"]),
            ("10 步重算 β=.51",c["rebuilt_stride10"]["metrics"],c["rebuilt_stride10"]["paired_vs_five"]),
            ("10 步重算 β=.30",c["rebuilt_stride10_fixed_beta"]["metrics"],c["rebuilt_stride10_fixed_beta"]["paired_vs_five"])]
        routines += [(k,w["metrics"],w["paired_vs_full"]) for k,w in c["elapsed_time"]["windows"].items()]
        for method,metrics,paired in routines:
            for key,label in MODES:
                mode=metrics["modes"][key]
                test=paired.get(key,{})
                rows.append([unit,method,label,n(metrics["auroc"]),pr(mode["recall"]),pr(mode["h_fpr"]),
                             n(mode["median_failure_trigger_step"],1),pval(test.get("recall",{}).get("p_exact")),
                             pval(test.get("h_fpr",{}).get("p_exact"))])
    app=["## 附表 · 新采集轨迹的完整对照", ""]
    app+=table(["队列","离线重放","阈值","融合 AUROC","失败 Recall · 95% CI","健康 H-FPR · 95% CI",
                "已触发失败中位 t*","Recall 配对 p","H-FPR 配对 p"],rows)
    return app


def _pairs(lines, rows):
    if rows:
        lines += ["**配对成功率差异**"]
        lines += table(["偏移", "A · K", "B · K", "OOD Δ pp", "OOD 胜/负 · p", "Clean Δ pp", "Clean 胜/负 · p"],
                       [[r.get("group"), f"{r.get('a')} · {r.get('k_a')}", f"{r.get('b')} · {r.get('k_b')}",
                         n(val(r,"main.delta_pp"), 1), pair(r.get("main")), n(val(r, "clean.delta_pp"), 1),
                         pair(r.get("clean"))] for r in rows])


def _part3(lines, parts):
    r = parts.get("part3_recipe_selection", {})
    screen = parts.get("part3_init_state_screen", {})
    lines += ["## Part 3 · 抗遗忘配方与机器人初态快筛", ""]
    if r:
        winner = r.get("selected_recipe")
        lines += [f"在 camera_view158 的 K=10 非封存留出上，Clean SR 达 17/20 后按 OOD 成功数选择配方。"
                  + (f"已锁定 Recipe-{winner}。" if winner else "当前没有可锁定的合格配方。"),
                  "", "Recipe-1 在 K>5 后用 lr=1e-4、4/16 锚定。Recipe-2 同学习率，锚定增至 6/16。其余预算及 K≤5 历史前缀共用。"]
        performance(lines, r.get("cells", []))
        _pairs(lines, r.get("paired_comparisons", []))
    else:
        lines += ["配方选型尚无最终结果。", ""]
    lines += ["**Robot Initial States**"]
    rows, labels = [], []
    for row in screen.get("rows", []):
        base, clean = row.get("base", {}), row.get("clean", {})
        label = row.get("variant_id", NA)
        rows.append([label, row.get("classification_difficulty"), pr(clean.get("sr")), pr(base.get("sr")),
                     n(row.get("drop_pp"), 1), pair(row.get("paired")), n(base.get("fused_auroc")),
                     n(base.get("inference_ms_per_env_step_amortized"), 2)])
        labels.append((label, (("初态偏移", base), ("匹配干净", clean))))
    lines += table(["实际变体", "公布难度", "匹配干净 SR · 95% CI", "偏移 Base SR · 95% CI", "掉点 pp",
                    "偏移胜/负 · p", "偏移融合 AUROC", "偏移 ms/步"], rows)
    if labels:
        monitoring(lines, labels)
    if screen.get("top3"):
        lines += ["高掉点候选按实测排序为" + "、".join(
            str(x.get("variant_id", x) if isinstance(x, dict) else x) for x in screen["top3"]) + "。", ""]
    for method_key in ("reset", "pairing"):
        if screen.get(method_key):
            lines += [screen[method_key], ""]
    if screen.get("expert"):
        info = screen["expert"]
        if isinstance(info, dict):
            lines += table(["无特权专家评估", "证据或方案"], info.items())
        else:
            lines += [str(info), ""]


def _part4(lines, parts):
    d = parts.get("part4_paired_matrix", {})
    lines += ["## Part 4 · 2×2 解耦、K 曲线与 Arm E 公平复核", ""]
    if not d:
        lines.append("配对矩阵尚无最终结果。")
        return
    performance(lines, unique_cells(d))
    for group, matrix in d.get("factorial", {}).items():
        effects = matrix.get("effects", {})
        lines += [f"**{group} 的适配位置与旁路效应**"]
        effects_rows = [[key, *(n(effect.get(c), 4) for c in ("bypass_on_minus_off", "location_c_minus_d", "interaction",
                                                               "c_on_minus_off", "d_on_minus_off"))]
                        for key, effect in effects.items() if isinstance(effect, dict)]
        lines += table(["指标（原始尺度）", "旁路开−关均值", "C−D 均值", "交互差中差", "C 臂开−关", "D 臂开−关"], effects_rows)
        _pairs(lines, matrix.get("paired_comparisons", []))
    _pairs(lines, d.get("paired_comparisons", []))
    fair = []
    index = {(c["group"], c["label"], c["k"]):c for c in d.get("cells", []) if c.get("status") == "PASS"}
    for group in ("camera_view158", "camera_view358"):
        for k in (5, 10):
            c, e = (index.get((group, arm + "-tuned", k)) for arm in ("C", "E"))
            if not c or not e:
                continue
            cd = val(c,"main.sr.numerator")
            ed = val(e,"main.sr.numerator")
            cg = val(c,"clean.sr.numerator")
            eg = val(e,"clean.sr.numerator")
            fair.append([group, k, cd, ed, ed-cd, cg, eg, eg-cg])
    if fair:
        lines += ["**等预算 E 与 C 的逐设置差异**"]
        lines += table(["偏移", "K", "C OOD 成功", "E OOD 成功", "E−C 局", "C Clean 成功", "E Clean 成功", "E−C 局"], fair)
        lines += ["这些配对结果量化所测学习率和锚定比例下的差异。仅凭这个样本量和两种架构，不能把剩余差异唯一归因于容量。", ""]


def _part5(lines, parts):
    d = parts.get("part5_forgetting", {})
    norm = parts.get("part5_clean_replay_normalization", {})
    lines += ["## Part 5 · 稠密采样防遗忘对照", ""]
    if norm:
        lines += [f"CleanReplay 的动作往返变换检查覆盖 {norm.get('examples')} 个 10 步示范块，"
                  f"最大绝对误差 {norm.get('max_abs'):.6g}，结果 {norm.get('status')}。", ""]
    if not d:
        lines.append("稠密采样五臂矩阵尚无最终结果。")
        return
    best = d.get("best_clean_replay")
    lines += ["固定每次 40 次优化、有效 batch=16，救场逐步采样、每段最多 120 环境步。NoAnc 不含锚定和干净回放。Weight-L2 的 weight_decay 为 0.1。"
              "两档 CleanReplay 分别使用 4/16、2/16 的有标签干净动作。VelAnc 用无标签基座速度场锚定。", "",
              (f"按 Clean SR 达到 85% 的设置数排序，再依次比较 OOD 和 Clean 总成功局数。全平局时优先采用 12.5% 档。本次选中 {best}。"
               if best else "未能在全部指定设置上锁定 CleanReplay 的最佳档。"), ""]
    if d.get("clean_replay_comparison"):
        lines += table(["回放档", "Clean SR ≥85% 的设置数", "三设置 Clean 成功数之和", "三设置 OOD 成功数之和"],
                       [[k,v.get("settings_clean_ge_85"),v.get("clean_successes"),v.get("ood_successes")]
                        for k,v in d["clean_replay_comparison"].items()])
    performance(lines, d.get("cells", []))
    _pairs(lines, d.get("paired_comparisons", []))


def _coord(x):
    if x is None:
        return NA
    if isinstance(x, dict):
        return ", ".join(f"{k}={n(v,3)}" for k, v in x.items())
    if isinstance(x, (list,tuple)):
        return "(" + ", ".join(n(v,3) for v in x) + ")"
    return str(x)


def _part6(lines, parts):
    tr = parts.get("part6_transfer", {})
    sn = parts.get("part6_sanity", {})
    lines += ["## Part 6 · 跨任务零样本与低偏移对照", "", "**零样本迁移**"]
    rows, labels = [], []
    for row in tr.get("rows", []):
        b, a, p = row.get("base", {}), row.get("adapted", {}), row.get("paired", {})
        name = row.get("target_variant", NA)
        rows.append([row.get("kind"), row.get("source_group"), name, row.get("k"), row.get("adapter_source",NA),
                     _coord(row.get("source_coordinates")), _coord(row.get("target_coordinates")), _coord(row.get("coordinate_delta")),
                     pr(b.get("sr")), pr(a.get("sr")), n(p.get("delta_pp"),1), pair(p),
                     n(b.get("inference_ms_per_env_step_amortized"),2), n(a.get("inference_ms_per_env_step_amortized"),2)])
        labels.append((name, (("Base",b), ("Arm C",a))))
    lines += table(["偏移", "训练来源", "未训目标", "适配 K", "模型来源", "源坐标", "目标坐标", "坐标差", "Base SR · 95% CI",
                    "C SR · 95% CI", "Δ pp", "胜/负 · p", "Base ms/步", "C ms/步"], rows)
    if labels:
        monitoring(lines, labels)
    if tr.get("totals"):
        lines += table(["跨任务汇总", "配对数", "净增成功局", "Δ pp", "胜/负 · p"],
                       [[kind, pp.get("n"), pp.get("delta_successes"), n(pp.get("delta_pp"),1), pair(pp)]
                        for kind, pp in tr["totals"].items()])
    for field in ("distance_definition","training_exclusion"):
        if tr.get(field):
            lines += [tr[field], ""]
    lines += ["**Light 与 Background 的完整流式部署**"]
    rows, labels = [], []
    for row in sn.get("rows", []):
        rr = row.get("stream_result", {})
        b, a = row.get("base", rr.get("base",{})), rr.get("main",{})
        pp = val(rr,"vs_base.main",{})
        name = row.get("variant_id",row.get("group",NA))
        rows.append([name,rr.get("n_stream"),rr.get("k"),rr.get("human_calls"),rr.get("human_steps"),rr.get("excluded_late_human_steps"),
                     pr(b.get("sr")),pr(a.get("sr")),n(pp.get("delta_pp"),1),pair(pp),n(rr.get("rohe_gain_per_human_step"),5),
                     " / ".join(n(u.get("seconds"),2) for u in rr.get("update_details", [])) or NA,n(rr.get("update_seconds_total"),2)])
        labels.append((name, (("Base",b),("Arm C",a))))
    lines += table(["实际变体", "流长", "有效 K", "求助", "人工总步", "清洗步", "Base SR · 95% CI", "C SR · 95% CI",
                    "Δ pp", "胜/负 · p", "ROHE", "逐次更新 s", "累计 s"], rows)
    if labels:
        monitoring(lines, labels)
    if sn.get("note"):
        lines += [sn["note"], ""]


def _status(part, final):
    if not part:
        return "FAIL" if final else "待验"
    return part.get("status", "WARN")


def render(payload):
    parts, s = payload.get("parts", {}), payload.get("safety", {})
    final = bool(payload.get("final", payload.get("status") != "IN_PROGRESS"))
    pytest = payload.get("pytest", {})
    checks = {}

    def check(key, state, evidence):
        checks[key] = {"status":state, "evidence":evidence}

    protected = s.get("protected", {})
    disk = s.get("bytes_added")
    safe = (s.get("sealed_hits") == 0 and s.get("sealed_counts") == {"test_sealed":290,"noise_sealed":80,"sanity_sealed":60}
            and protected.get("differences") == 0 and disk is not None and 0 <= disk < 5_000_000_000
            and (not final or val(s,"artifact_audit.status")=="PASS"))
    check("全局隔离、封存与磁盘", "PASS" if safe else "FAIL",
          f"封存拒绝 {s.get('sealed_hits',NA)}，保护差异 {protected.get('differences',NA)}，实际占用 {n(disk/1e9 if disk is not None else None)} GB。")
    final_archives=s.get("artifact_audit") or {}
    if final:
        check("单进程常驻与适配器归档",final_archives.get("status","FAIL"),
              f"常驻加载事件 {final_archives.get('resident_load_events',NA)} 次，PID {final_archives.get('policy_pids',NA)}，"
              f"逐张量检查 {final_archives.get('adapter_count',NA)} 个适配器文件。")
    pytest_ok = bool(pytest.get("tests")) and not any(pytest.get(k,0) for k in ("errors","failures","skipped"))
    check("P1 硬单测", "PASS" if pytest_ok else ("FAIL" if final or pytest else "待验"),
          f"pytest 共 {pytest.get('tests',0)} 项，通过 {pytest.get('passed',0)} 项。")
    files = [
        ("P1 延迟、训练显存与归档", "part1_latency_vram", "基准含空卡核验，编译可选项失败将保留具体回退原因。"),
        ("P2 历史监控 CPU 复算", "part2_monitor_audit", "按冻结的 69 局校准及原排程序列评估四组偏移。"),
        ("P2 新轨迹补充复核", "part2_supplement_new_traces", "独立复算新收集的非封存留出，对照稀疏打分与真实十步通道重算。"),
        ("P3 续训配方", "part3_recipe_selection", "K=10 的 Clean SR 须达到 85%。"),
        ("P3 初态快筛", "part3_init_state_screen", "非封存独立初态及配对干净参照。"),
        ("P4 解耦矩阵与等预算对照", "part4_paired_matrix", "两组 2×2、四组 C 曲线与两组 C/E 等预算对照。"),
        ("P5 防遗忘与 CleanReplay", "part5_forgetting", "五种方法、三组设置及两档有标签干净回放。"),
        ("P5 干净示范归一化", "part5_clean_replay_normalization", "以物理动作往返检查验证归一化。"),
        ("P6 跨任务迁移", "part6_transfer", "冻结迁移过程，逐任务配对 Base 与已训练 Arm C。"),
        ("P6 低偏移对照", "part6_sanity", "每组最多 15 局流或达到 K=5，再作配对留出。")]
    for key, name, desc in files:
        p = parts.get(name)
        state = _status(p,final)
        if state == "RUNNING":
            state = "FAIL" if final else "进行中"
        if p:
            desc = p.get("limitation") or p.get("reason") or desc
        elif final:
            desc = f"缺少 {name}.json。"
        else:
            desc = "结果尚未提交。"
        if p and state in ("PASS","WARN","FAIL"):
            if name == "part1_latency_vram":
                times=p.get("latencies",{})
                fallback=sum(v.get("mode")=="eager_fallback" for v in times.values())
                desc=(f"旧双前缀 {n(val(times,'legacy_eager_stride5.mean_chunk_ms'),1)} ms/块，"
                      f"缓存旁路 {n(val(times,'cached_eager_stride5.mean_chunk_ms'),1)} ms/块。"
                      f"编译回退 {fallback} 项，40 步训练 {n(val(p,'update.seconds'),2)} s。")
            elif name == "part2_monitor_audit":
                desc=(f"历史 {len(p.get('cells',{}))} 个队列中 {p.get('full_trace_cells',0)} 个提供完整时序。"
                      + (p.get("limitation") or "原始轨迹可用于精确配对重放。"))
            elif name == "part3_recipe_selection":
                winner=p.get("selected_recipe")
                c=next((c for c in p.get("cells",[]) if c.get("label")==f"recipe-{winner}" and c.get("k")==10),{})
                desc=(f"锁定 Recipe-{winner}，K=10 时 OOD {pr(val(c,'main.sr'))}，"
                      f"Clean {pr(val(c,'clean.sr'))}。" if winner else "未锁定满足 Clean SR ≥85% 的正式配方。")
            elif name == "part3_init_state_screen":
                drops=[r.get("drop_pp") for r in p.get("top3",[]) if r.get("drop_pp") is not None]
                desc=f"评估 {len(p.get('rows',[]))} 个初态偏移。前三个相对配对干净对照的 SR 掉点为 " + "、".join(n(v,1) for v in drops) + " pp。"
            elif name == "part4_paired_matrix":
                groups=p.get("factorial",{})
                count=sum(len(v.get("cells",[]))==4 and all(c.get("status")=="PASS" for c in v["cells"]) for v in groups.values())
                desc=f"两组计划中的 2×2 矩阵有 {count} 组四格齐备，C/E 配方号为 {p.get('selected_recipe') or NA}。"
            elif name == "part5_forgetting":
                desc=f"已测 {sum(c.get('status')=='PASS' for c in p.get('cells',[]))}/15 个设置。综合配对留出选中 {p.get('best_clean_replay') or NA}。"
            elif name == "part6_transfer":
                desc="在冻结的目标任务初态上，" + "，".join(f"{k} 净增 {v['delta_successes']}/{v['n']} 局（p={pval(v['mcnemar_exact_twosided_p'])}）" for k,v in p.get("totals",{}).items()) + "。"
            elif name == "part2_supplement_new_traces":
                desc=f"新数据独立复算 {p.get('unique_cohorts',len(p.get('cells',{})))} 个队列、{len(p.get('groups',[]))} 种偏移。"
        if name == "part6_sanity" and p and state == "PASS":
            declines = [r["group"] for r in p.get("rows", []) if val(r, "stream_result.vs_base.main.delta_successes", 0)<0]
            if declines:
                state = "WARN"
                desc = "下列队列的配对留出成功局数低于 Base，" + "、".join(declines) + "。尚未证实无退化。"
        check(key, state, desc)
    nonpass = [k for k,v in checks.items() if v["status"] != "PASS"]
    result = "FAIL" if any(v["status"] == "FAIL" for v in checks.values()) else ("WARN" if nonpass else "PASS")
    latency = parts.get("part1_latency_vram", {})
    latencies = latency.get("latencies", {})
    required_eager = ("base_eager_stride5", "legacy_eager_stride5", "cached_eager_stride5", "cached_eager_stride10")
    compile_only_warning = (latency.get("status") == "WARN"
                            and all(val(latencies, f"{key}.status") == "PASS" for key in required_eager)
                            and val(latency, "update.idle_gpu_at_boundaries") is True
                            and all(v.get("status") == "PASS" or v.get("mode") == "eager_fallback"
                                    for v in latencies.values()))
    advisory = ["P1 延迟、训练显存与归档"] if compile_only_warning else []
    blockers = [key for key in nonpass if key not in advisory]
    payload["status"] = result if final else "IN_PROGRESS"
    payload["acceptance"] = checks
    payload["phase2b_readiness"] = {"ready":final and not blockers, "open_items":blockers, "advisories":advisory,
                                    "scope":["FlowDAgger","TimelyDAgger","Robometer-4B"]}
    lines = ["", "## 验收结论", "",
             (f"**最终状态 {result}。** " if final else "**当前为阶段性报告。** ")
             + ("可以启动 FlowDAgger、TimelyDAgger 与 Robometer-4B 后半程实验。"
                if payload["phase2b_readiness"]["ready"] else
                "当前证据尚不足以验收并立即启动 FlowDAgger、TimelyDAgger 与 Robometer-4B 后半程实验。")]
    lines += table(["验收项","状态","依据"], [[k,v["status"],v["evidence"]] for k,v in checks.items()])
    if advisory:
        lines += ["Eager 延迟与空卡训练基准均已验收。可选编译回退列为性能备注。", ""]
    lines += ["**封存清单**"]
    hashes=s.get("manifest_sha256") or {}
    lines += table(["集合","封存局数","SHA256"], [[k,s.get("sealed_counts",{}).get(k),hashes.get(f)]
                           for k,f in (("test_sealed","splits_v2.json"),("noise_sealed","noise_sealed.json"),("sanity_sealed","sanity_sealed.json"))])
    if final_archives:
        lines += table(["归档文件","臂","bf16 仅 LoRA","参数数","字节数","SHA256"],
                       [[z.get("path"),z.get("arm"),z.get("bf16_lora_only"),z.get("numel"),z.get("bytes"),z.get("sha256")]
                        for z in final_archives.get("checkpoints",[])])
    lines += ["无人值守实验中的“人工救场”按历史部署协议，由同一基座策略读取仿真器同步的干净渲染后代行。"
              "总账统计该救场代理实际执行的动作步，包含被清洗的晚报警片段。未观测真人操作时长，因此仅报告每代理救场步的 ROHE。", ""]
    lines += ["SR、Recall 与 H-FPR 均显示分子/分母、百分比和 95% Wilson 区间。分母为零的比率留空。"
              "胜/负为相同初态与种子上仅 A 成功/仅 B 成功的局数，p 为精确双侧 McNemar 检验。"
              "ROHE 为同批 OOD 相对 Base 的净增成功局数除以全部人工救场步数，含晚报警片段。", ""]
    _part1(lines,parts,pytest)
    appendix = _part2(lines,parts)
    extra = _supplement(lines,parts)
    _part3(lines,parts)
    _part4(lines,parts)
    _part5(lines,parts)
    _part6(lines,parts)
    if appendix:
        lines += appendix
    if extra:
        lines += extra
    return lines
