"""Pure formatting for the independently verified paired metrics."""
from collections import defaultdict

METHODS = ("Base", "GuardAdapt", "CleanReplay-12.5%", "Arm D", "FlowDAgger-Fair", "TimelyDAgger-Fair", "Elapsed-ArmC")
FAMILIES = {"all":"全部", "camera":"相机", "noise":"噪声", "degraded":"Base SR < 80%"}
STRATA = ("all", "camera", "init_state", "layout", "noise", "light", "background", "clean")
MONITORS = {"dd":"DD static", "aci":"DD ACI", "elapsed":"Elapsed", "bridge":"Bridge-PCA"}
LABELS = {"all":"All", "camera":"Camera", "init_state":"Initial state", "layout":"Layout", "noise":"Noise",
          "light":"Light", "background":"Background", "clean":"Clean"}
STATEMENT = ("所有方法严格评测于同一预注册封存集划分，其中 GuardAdapt（3 seeds）沿用原封存存档，"
             "外部基线 FlowDAgger-Fair 与 TimelyDAgger-Fair 使用仅在开发集修复并锁参后的公平实现，"
             "另增预注册超时阈值闭环对照 Elapsed-ArmC。")
DASH = "—"


def number(x, decimals=2):
    return DASH if x is None else f"{x:.{decimals}f}"


def pct(x):
    return DASH if x is None else number(100 * x, 1)


def pvalue(x):
    return DASH if x is None else f"{x:.4g}"


def sr(q, *, counts=False, ci=False):
    if not q or q["value"] is None:
        return DASH
    s = pct(q["value"])
    if counts:
        s += f" ({q['count']}/{q['n']})"
    interval = q.get("wilson95")
    if ci and interval:
        s += f" [{pct(interval[0])}, {pct(interval[1])}]"
    return s


def count(x):
    return DASH if x is None else str(x)


def ratio(a, b):
    return DASH if not b else f"{a}/{b} ({pct(a/b)}%)"


def gain_loss(q):
    return f"{q['gained']} / {q['lost']}"


def md_table(columns, rows):
    def cell(v):
        return str(v).replace("|", r"\|").replace("\n", " ")
    return ["| " + " | ".join(map(cell, row)) + " |" for row in (columns, ["---"] * len(columns), *rows)]


def tex_escape(value):
    codes = {"%":r"\%", "&":r"\&", "_":r"\_", "#":r"\#", "$":r"\$", "{":r"\{", "}":r"\}",
             "^":r"\textasciicircum{}", "~":r"\textasciitilde{}", "\\":r"\textbackslash{}",
             DASH:"--", "±":r"$\pm$"}
    return "".join(codes.get(c, c) for c in str(value))


def tex_panel(cols, rows):
    def row(values):
        return " & ".join(tex_escape(v) for v in values) + r" \\"
    # Shrink only panels wider than the text block, including in a two-column manuscript.
    return [r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{l" + "r" * (len(cols)-1) + "}",
            r"\toprule", row(cols), r"\midrule", *(row(r) for r in rows), r"\bottomrule",
            r"\end{tabular}", r"\end{adjustbox}"]


def tex_table(label, caption, panels, note):
    parts = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}",
             r"\label{tab:" + label + "}", r"\begingroup\scriptsize\setlength{\tabcolsep}{3pt}"]
    for columns, rows in panels:
        parts += tex_panel(columns, rows)
        parts.append(r"\par\smallskip")
    return parts + [r"\parbox{0.98\textwidth}{" + note + "}", r"\endgroup", r"\end{table*}", ""]


def method_rank(row):
    return (row["k"], METHODS.index(row["method"]), row["seed"])


def families_by_policy(rows):
    policies = defaultdict(dict)
    for row in rows:
        policies[row["method"], row["seed"], row["k"]][row["family"]] = row
    return policies


def subset_labels(m):
    names = []
    for r in m["by_variant"]:
        if r["variant_id"] not in names:
            names.append(r["variant_id"])
    return names


def frozen_rows(m):
    rows = []
    for family in STRATA:
        s = m["table2"]["strata"][family]
        for name, monitor in MONITORS.items():
            q = s["monitors"][name]
            vals = []
            for window in ("full", "same_window"):
                result = q[window]
                vals += ([number(result["auroc"], 3), sr(result["recall"]), sr(result["h_fpr"]),
                          number(result["median_t_star"], 1)] if result else [DASH] * 4)
            rows.append([LABELS[family], s["sr"]["n"], sr(s["sr"]), monitor,
                         number(q["t_cut"], 1), *vals])
    return rows


def sanity_rows(m):
    rows = []
    for i, (variant, scene) in enumerate(m["table3"]["paired_by_scene"].items(), 1):
        for side, label in (("shift", "OOD"), ("clean", "Clean")):
            d = scene[side]
            rows.append([f"S{i}", label, sr(d["base_sr"], counts=True), sr(d["arm_c_sr"], counts=True),
                         gain_loss(d["paired"]), pvalue(d["paired"]["p_exact"]),
                         sr(d["base_h_fpr"]), sr(d["arm_c_h_fpr"]), scene["actual_k"], scene["calls"],
                         scene["deployed"], scene["proxy_steps"]])
    return rows


def formatted_tables(m):
    policies = families_by_policy(m["table1"])
    stats, resources = [], []
    for (method, seed, k), fam in sorted(policies.items(), key=lambda x: method_rank(x[1]["all"])):
        base = method == "Base"
        if base and k != 5:
            continue
        q = fam["all"]
        tag = [method, DASH if base else seed, DASH if base else k]
        stats.append([*tag, *(sr(fam[f]["ood_sr"], ci=True) for f in ("camera", "noise", "all")),
                      pct(q["clean_macro_sr"]), DASH if base else gain_loss(q["vs_base"]),
                      DASH if base else pvalue(q["vs_base"]["p_exact"])])
        resources.append([*tag, q["calls"], q["proxy_steps"], number(q["rohe"], 4),
                          number(q["update_seconds"], 1), number(q["peak_training_GiB"]),
                          number(q["peak_evaluation_GiB"]), q["exhausted"]])
    for k in (5, 10):
        averages = {r["family"]:r for r in m["multiseed"] if r["k"] == k}
        vals = [pct(averages[f]["ood_mean"]) + " ± " + pct(averages[f]["ood_sd"])
                for f in ("camera", "noise", "all")]
        a = averages["all"]
        stats.append(["GuardAdapt", "Mean ± SD", k, *vals, pct(a["clean_mean"]) + " ± " + pct(a["clean_sd"]),
                      DASH, DASH])
    t1 = [(["Method", "Seed", "K", "Camera SR", "Noise SR", "OOD SR", "Clean SR", "Gain / loss", "p vs Base"], stats),
          (["Method", "Seed", "K", "Calls", "Proxy steps", "ROHE", "Update s", "Train GiB", "Eval GiB", "Exhausted"], resources)]
    t2 = [(["Stratum", "n", "Base SR", "Monitor", "Cut step", "AUC", "Recall", "H-FPR", "Alarm step",
            "Cut AUC", "Cut recall", "Cut H-FPR", "Cut alarm step"], frozen_rows(m))]
    t3 = [(["Scene", "Holdout", "Base SR", "GA SR", "Gain / loss", "p vs Base", "Base H-FPR", "GA H-FPR",
            "Actual K", "Calls", "Deployed", "Steps"], sanity_rows(m))]
    return t1, t2, t3


def pair_matrix(m):
    aliases = ("Base", "GA", "CR", "D", "Flow", "Timely", "Elapsed")
    matches = {(r["k"], frozenset((r["method"], r["reference"]))):r["paired"]["p_exact"]
               for r in m["comparisons"] if r["family"] == "all"}
    rows = []
    for i, method in enumerate(METHODS[1:], 1):
        row = [aliases[i]]
        for j, other in enumerate(METHODS[:-1]):
            pair = frozenset((method, other))
            row.append(" / ".join(pvalue(matches[k, pair]) for k in (5, 10)) if j < i else DASH)
        rows.append(row)
    return ["p: K=5 / K=10", *aliases[:-1]], rows


def paper(m, t1, t2, t3):
    lines = [r"% Requires booktabs and adjustbox. Percentages are reported on a 0--100 scale.", ""]
    lines += tex_table("p3-fair-main", "Autonomous success and rescue cost on the sealed persistent shifts.", [*t1, pair_matrix(m)],
           r"Camera and noise contribute 80 paired OOD holdouts each. Brackets are 95\% Wilson intervals. "
           r"Clean SR is the shift-macro average on 30 shared instances. The two-sided exact McNemar test pairs "
           r"each deployment seed with the frozen Base on identical OOD instances and seeds. "
           r"GuardAdapt means and sample SDs describe the three deployment seeds. $K$ caps effective updates. "
           r"Exhausted counts streams that used the complete roster before reaching that cap. "
           r"ROHE counts net additional OOD successes per proxy step; zero steps leave it undefined. "
           r"Update time is cumulative, and memory is peak allocated GPU memory. "
           r"GuardAdapt uses its original sealed archive. FlowDAgger-Fair and TimelyDAgger-Fair use development-only "
           r"repairs and locks. Elapsed-ArmC uses the pre-registered timeout with the same rescue procedure and Arm C. "
           r"The lower triangle reports all seed-zero pairwise tests for $K=5$ and $K=10$; method order matches the main panel.")
    lines += tex_table("p3-fair-frozen", "Frozen-policy monitoring on the 430 original sealed episodes.", t2,
           r"Recall and healthy false-positive rate (H-FPR) are percentages. Alarm step is the median first alarm "
           r"among detected failures. The common window ends before the median successful episode length of that "
           r"stratum. A dash marks an undefined statistic. The elapsed threshold is 337 environment steps, "
           r"calibrated on 69 healthy development episodes; strict thresholding on the five-step grid first fires at 340.")
    sanity_names = "; ".join("S" + str(i) + " = " + tex_escape(v.split("/")[-1]).replace(r"\_", r"\_\allowbreak{}")
                             for i, v in enumerate(m["table3"]["paired_by_scene"], 1))
    lines += tex_table("p3-fair-low", "Low-shift paired safety outcomes in four sealed scenes.", t3,
           r"Each scene contributes 15 OOD holdouts. Each policy is evaluated on the same 30 clean instances. "
           r"The test is exact two-sided McNemar. Deployment counts and rescue steps repeat across the two "
           r"holdout rows of each scene. " + sanity_names + ".")
    return "\n".join(lines)


def paired_rows(rows):
    return [[FAMILIES[r["family"]], r["k"], r["method"], r["reference"],
             r["paired"]["n_pairs"], gain_loss(r["paired"]), pvalue(r["paired"]["p_exact"])] for r in rows]


def markdown(m, t1, t2, t3):
    audit = m["audit"]
    lines = ["# GuardAdapt v3.1 封存集公平评测", "", STATEMENT, "",
             f"持久化偏移完成 {audit['main_streams']} 条流、{audit['main_checkpoints']} 个检查点。"
             f"另有 {audit['sanity_streams']} 条低偏移流。已核对 {audit['protected_files']:,} 个受保护文件、"
             f"{audit['paired_holdout_outcomes']:,} 条留出配对结果和 {audit['adapter_archives']} 份权重归档。"
             f"意外泄漏错误 {audit['unexpected_leakage_errors']} 次，临时样本残留 {audit['temporary_samples']} 个，"
             f"记录的最低剩余磁盘空间为 {audit['min_free_GB']:.2f} GB。", "",
             "## 表 1　持久化偏移的成功率与救援成本", "",
             "SR 以百分数表示，方括号内为逐种子的 95% Wilson 区间。每个检查点含相机和噪声各 80 个 OOD 配对局。"
             "Clean SR 对 10 个适配策略等权平均，每个策略使用相同的 30 个干净实例。GuardAdapt 的均值和样本标准差跨 3 个种子计算。", ""]
    lines += md_table(["方法", "种子", "目标 K", "相机 SR %", "噪声 SR %", "全部 OOD SR %", "Clean SR %", "较 Base 获益 / 退化", "McNemar p"], t1[0][1])
    lines += ["", "获益指同一实例与配对种子下 Base 失败且当前方法成功，退化为相反方向。"
              "p 值使用精确双侧 McNemar 检验。ROHE 为 OOD 获益局数与退化局数之差除以累计代理步数，"
              "分母为零或指标无定义时记为 —。更新秒数累计到对应检查点，显存取各流峰值。"
              "耗尽流在可用部署实例用完后按实际完成的更新数评测。", ""]
    lines += md_table(["方法", "种子", "目标 K", "求助次数", "代理步数", "ROHE", "累计更新秒", "训练峰值 GiB",
                       "评测峰值 GiB", "耗尽流"], t1[1][1])

    lines += ["", "### 相机与噪声分组的性能及资源", ""]
    rows = []
    for r in sorted((q for q in m["table1"] if q["family"] in ("camera", "noise")), key=method_rank):
        base = r["method"] == "Base"
        if base and r["k"] == 10:
            continue
        rows.append([FAMILIES[r["family"]], r["method"], DASH if base else r["seed"], DASH if base else r["k"],
                     sr(r["ood_sr"], counts=True, ci=True), pct(r["clean_macro_sr"]),
                     r["calls"], r["proxy_steps"], number(r["rohe"], 4), number(r["update_seconds"], 1),
                     number(r["peak_training_GiB"]), number(r["peak_evaluation_GiB"]), r["exhausted"],
                     DASH if base else gain_loss(r["vs_base"]), DASH if base else pvalue(r["vs_base"]["p_exact"])])
    lines += md_table(["偏移", "方法", "种子", "K", "OOD SR % [95% CI]", "Clean SR %", "求助", "代理步", "ROHE",
                       "更新秒", "训练 GiB", "评测 GiB", "耗尽流", "获益 / 退化", "McNemar p"], rows)
    lines += ["", "### 各场景族的配对比较", "",
              "每行以候选法相对参照法计算获益、退化与精确双侧 p 值，均用部署种子 0。", ""]
    comparison_columns = ["场景族", "K", "方法", "参照", "配对局数", "获益 / 退化", "McNemar p"]
    lines += md_table(comparison_columns, paired_rows([r for r in m["comparisons"] if r["family"] != "degraded"]))

    lines += ["", "## 表 2　430 局冻结基座监控", "",
              "表中给出完整回合以及共同时间窗内的 AUROC、失败召回率、健康局误报率和被检出失败的中位首次报警步。"
              "共同时间窗截于各场景族成功局的中位结束步，仅计入该步之前的观测。", ""]
    lines += md_table(["场景族", "局数", "Base SR %", "监控器", "截点", "AUROC", "召回 %", "H-FPR %", "报警步",
                       "截窗 AUROC", "截窗召回 %", "截窗 H-FPR %", "截窗报警步"], t2[0][1])
    lines += ["", "## 表 3　低偏移下的配对无害性检验", "",
              "每个场景含 15 局 OOD 留出，各适配策略复用同一组 30 局 Clean 留出。求助数、部署局数及代理步数按流统计。", ""]
    lines += md_table(["索引", "低偏移变体"], [[f"S{i}", f"`{v}`"] for i,v in enumerate(m["table3"]["paired_by_scene"], 1)])
    lines += [""] + md_table(["场景", "留出集", "Base SR % (成功/局数)", "GuardAdapt SR % (成功/局数)", "获益 / 退化",
                             "McNemar p", "Base H-FPR %", "GuardAdapt H-FPR %", "实际 K", "求助数", "部署局数", "代理步数"], t3[0][1])
    safety = m["table3"]["safety_assessment"]
    for side, label in (("shift", "OOD"), ("clean", "Clean")):
        q = safety[side]
        lower = q["scenes_with_lower_sr"]
        flags = "、".join(f"`{v}`" for v in lower) if lower else "0 个"
        lines += ["", f"{label} 留出累计观察到 {q['gained_pairs']} 对获益、{q['lost_pairs']} 对退化。成功率下降的场景为 {flags}。"]
    lines += ["", f"低偏移部署共求助 {safety['calls']}/{safety['deployed']} 局，使用 {safety['proxy_steps']} 个代理步。"
              "求助率与 H-FPR 为描述性结果。", "",
              "## 深度拆解 1　逐场景与真掉点子集", "",
              "场景索引对应协议中的完整变体标识。各行的成功率旁保留分子和分母，以便核对 16 局 OOD 与 30 局 Clean 留出。", ""]
    names = subset_labels(m)
    ids = {v:f"V{i}" for i,v in enumerate(names, 1)}
    index = {r["variant_id"]:r["base_sr"] for r in m["by_variant"]}
    lines += md_table(["索引", "持久化变体", "Base OOD SR %", "Base SR < 80%"],
                      [[ids[v], f"`{v}`", sr(index[v], counts=True), "是" if index[v]["value"] < .8 else "否"] for v in names])
    by_scene = defaultdict(list)
    for r in m["by_variant"]:
        by_scene[r["variant_id"]].append(r)
    for v in names:
        rows = []
        for r in sorted(by_scene[v], key=method_rank):
            base = r["method"] == "Base"
            if base and r["k"] != 5:
                continue
            rows.append([r["method"], DASH if base else r["seed"], DASH if base else r["k"], count(r["actual_k"]),
                         sr(r["ood_sr"], counts=True), sr(r["clean_sr"], counts=True), r["calls"], r["proxy_steps"],
                         DASH if base else gain_loss(r["vs_base"]), DASH if base else pvalue(r["vs_base"]["p_exact"])])
        lines += ["", f"### {ids[v]}　`{v}`", ""] + md_table(["方法", "种子", "目标 K", "实际 K", "OOD SR %",
                         "Clean SR %", "求助", "代理步", "较 Base 获益 / 退化", "McNemar p"], rows)
    lines += ["", "### Base SR < 80% 的场景子集", "",
              "按冻结 Base 在单场景 16 个 OOD 留出局的成功率严格低于 80% 选取，复用相同场景的全部配对结果。"
              "这一按观测基座成功率分层的结果用于描述掉点场景。", ""]
    degraded = [r for r in m["table1"] if r["family"] == "degraded"]
    lines += md_table(["方法", "种子", "K", "OOD SR % [95% CI]", "Clean SR %", "求助", "代理步", "获益 / 退化", "McNemar p"],
                 [[r["method"], r["seed"], r["k"], sr(r["ood_sr"], counts=True, ci=True), pct(r["clean_macro_sr"]),
                   r["calls"], r["proxy_steps"], gain_loss(r["vs_base"]), pvalue(r["vs_base"]["p_exact"])]
                  for r in sorted(degraded, key=method_rank)])
    lines += [""] + md_table(comparison_columns, paired_rows([r for r in m["comparisons"] if r["family"] == "degraded"]))

    lines += ["", "## 深度拆解 2　GuardAdapt 与 Elapsed-ArmC 的闭环对照", "",
              "两法均用部署种子 0、相同救场代理和 Arm C 更新。Elapsed-ArmC 沿用 69 局健康开发局预注册的阈值，"
              "每 5 步重规划，严格超过 337 步时首次可在第 340 步接管。报警步与救场长度为求助局均值，"
              "救回比例以接管后整局最终成功计。各法的前缀长度随有效更新进度变化。", ""]
    main = {(r["method"], r["k"]):r for r in m["table1"] if r["seed"] == 0 and r["family"] == "all"}
    records = [r for r in m["comparisons"] if r["family"] == "all"
               and {r["method"], r["reference"]} == {"GuardAdapt", "Elapsed-ArmC"}]
    head = []
    for r in sorted(records, key=lambda x: x["k"]):
        k = r["k"]
        ga, elapsed = [main[method, k] for method in ("GuardAdapt", "Elapsed-ArmC")]
        p = r["paired"]
        win, loss = (p["gained"], p["lost"]) if r["method"] == "GuardAdapt" else (p["lost"], p["gained"])
        head.append([k, sr(ga["ood_sr"], counts=True), sr(elapsed["ood_sr"], counts=True),
                     pct(ga["ood_sr"]["value"] - elapsed["ood_sr"]["value"]), f"{win} / {loss}", pvalue(p["p_exact"]),
                     f"{ga['proxy_steps']} / {elapsed['proxy_steps']}", number(ga["rohe"], 4) + " / " + number(elapsed["rohe"], 4)])
    lines += md_table(["K", "GuardAdapt OOD SR %", "Elapsed-ArmC OOD SR %", "GuardAdapt 差值（百分点）",
                       "较秒表获益 / 退化", "配对 McNemar p", "代理步 GA / 秒表", "ROHE GA / 秒表"], head) + [""]
    clock = []
    for r in m["clock_comparison"]:
        clock.append([ids[r["variant_id"]], r["k"], r["method"], r["n_stream"], r["calls"],
                      number(r["mean_first_alarm"], 1), number(r["mean_rescue_steps"], 1),
                      ratio(r["rescued_after_call"], r["calls"]), r["common_deployments"], r["common_calls"],
                      ratio(r["common_rescued"], r["common_calls"]), sr(r["ood_sr"], counts=True), number(r["rohe"], 4)])
    lines += md_table(["场景", "K", "方法", "部署局", "求助", "平均报警步", "每次救场步数", "接管后成功 / 求助",
                       "共同部署局", "共同报警局", "共同报警中成功 / 局数", "OOD SR %", "ROHE"], clock)
    lines += ["", "接管后成功率描述模拟救场后的最终任务完成情况，单凭这一比例无法识别接管的因果效应。共同部署按实例与配对种子匹配，"
              "共同报警局限定为两法均接管的匹配部署。", ""]
    return "\n".join(lines)


def render(metrics):
    """Return the LaTeX three-table manuscript fragment and the Markdown results report."""
    if metrics["table2"]["n_original"] != 430:
        raise ValueError("Unexpected original frozen-monitor cohort size")
    t1, t2, t3 = formatted_tables(metrics)
    return paper(metrics, t1, t2, t3), markdown(metrics, t1, t2, t3)
