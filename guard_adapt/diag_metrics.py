"""GuardAdapt diagnostic episode audit, paired comparisons and GO decision."""
from __future__ import annotations

import math
from pathlib import Path

from guard_adapt import pilot_metrics as baseline_metrics
from guard_adapt.gate0a_v2 import selected_config
from guard_adapt.pilot_data import atomic, json_file
from guard_adapt.seal import load_seal

OUT = Path(__file__).resolve().parents[1] / "outputs/guard_adapt_diag"
ARMS = ("Base", "C", "C+", "D")
ISOLATED = ("C", "C+")
LIMITS = dict(ood_gain_pp=25, clean_forgetting_pp=3, fused_auroc=0.85,
              ood_recall=0.70, max_update_seconds=30, required_groups=2,
              unit_time_goal_seconds=25, desired_update_seconds=20,
              noisy_ood_gain_pp=20, noisy_clean_forgetting_pp=3.5)


def summarize(main, clean, stream, updates, config):
    """Audit held-out episodes using the actual per-episode peak of the deployed monitor."""
    if len(main) != 20 or len(clean) != 20:
        raise ValueError("A complete diagnostic cell requires 20 main and 20 clean episodes")
    result = baseline_metrics.summarize(main, clean, [], stream, updates, config)
    rounds = []
    human_total = 0
    calls = []
    for index, entry in enumerate(stream, 1):
        if entry["instance"]["perturbation_type"] == "clean":
            raise ValueError("Unexpected clean deployment instance")
        if entry["called"]:
            calls.append(dict(episode=index, instance_id=entry["instance_id"],
                              first_alarm=entry["first_alarm"], raw_human_samples=entry["raw_human_samples"],
                              human_samples=entry["human_samples"], human_steps=entry["human_steps"],
                              late_fragment=entry["late_fragment"], effective_update=entry["effective_update"]))
        if entry["late_fragment"] and (entry["human_samples"] or entry["effective_update"]):
            raise ValueError("Late fragment included in training")
        if not entry["effective_update"]:
            continue
        n = int(entry["human_samples"])
        if not n or n != entry["human_steps"]:
            raise ValueError("An effective rescue must contribute one example per executed step")
        human_total += n
        rounds.append(dict(k=len(rounds)+1, stream_episode=index, instance_id=entry["instance_id"],
                           human_samples=n, cumulative_human_samples=human_total))
    if len(rounds) != len(updates):
        raise ValueError("Number of measured updates differs from eligible rescues")
    for event, update in zip(rounds, updates):
        secs = float(update["seconds"])
        if not math.isfinite(secs) or secs <= 0 or update["steps"] != 40:
            raise ValueError("A batch update must record 40 completed steps and positive elapsed time")
        event.update(seconds=secs, peak_bytes=update["peak_bytes"])
    if len({s["instance_id"] for s in stream}) != len(stream):
        raise ValueError("Deployment stream reused a physical initialization")
    result.update(rounds=rounds, stream_alarms=calls, human_samples=human_total,
                  updates_within_20s=sum(r["seconds"] <= 20 for r in rounds),
                  raw_human_samples=sum(r["raw_human_samples"] for r in calls),
                  late_fragments=sum(r["late_fragment"] for r in calls),
                  fused_auroc=result["monitor_auroc"], probe_auroc=result.pop("ood_auroc"))
    return result


def _index(rows):
    cells = {(r["group"], r["arm"]): r for r in rows}
    if len(cells) != len(rows):
        raise ValueError("Duplicate core cell")
    return cells


def _successes(row, cohort):
    return row["cohorts"][cohort]["successes"]


def _ids(row, cohort):
    return [e["instance_id"] for e in row["cohorts"][cohort]["episodes"]]


def _audit_row(row, base):
    if row["arm"] not in ARMS or row["k"] != (0 if row["arm"] == "Base" else 5):
        raise ValueError(f"Unexpected diagnostic cell {(row['group'], row['arm'], row['k'])}")
    if len(row["rounds"]) != row["k"] or row["sealed_hits"] != 0:
        raise ValueError("Cell has an invalid update count or seal audit")
    for key in ("main", "clean"):
        subjects = _ids(row, key)
        if len(subjects) != 20 or len(set(subjects)) != 20 or subjects != _ids(base, key):
            raise ValueError(f"Expected the same ordered 20 {key} instances across arms")
        for e in row["cohorts"][key]["episodes"]:
            baseline_metrics._check_id(e)


def _delta(x, y):
    return x - y if x is not None and y is not None else None


def select_noisy(rows):
    """Pick the largest integer OOD success-count gain on the common 20-instance test."""
    cells = _index(rows)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    if len(groups) != 3 or len(rows) != 12:
        raise ValueError("Noisy selection requires a complete 3 x 4 diagnostic matrix")
    ranked = []
    for group in groups:
        for arm in ISOLATED:
            base, row = cells[group, "Base"], cells[group, arm]
            _audit_row(row, base)
            gain = _successes(row, "main") - _successes(base, "main")
            ranked.append((gain, -ISOLATED.index(arm), -groups.index(group), group, arm))
    return max(ranked)[-2:]


def _compare(row, base, d_row):
    gain = 5 * (_successes(row, "main") - _successes(base, "main"))
    forget = 5 * (_successes(base, "clean") - _successes(row, "clean"))
    result = dict(ood_gain_pp=gain, clean_forgetting_pp=forget)
    for other, label in ((base, "base"), (d_row, "d")):
        for score in ("probe_auroc", "fused_auroc"):
            result[f"{score}_minus_{label}"] = _delta(row[score], other[score]) if other else None
    criteria = dict(ood_gain=gain >= LIMITS["ood_gain_pp"],
                    clean_retention=forget <= LIMITS["clean_forgetting_pp"],
                    deployed_monitor=row["fused_auroc"] is not None and row["fused_auroc"] >= LIMITS["fused_auroc"],
                    failure_recall=row["ood_recall"] is not None and row["ood_recall"] >= LIMITS["ood_recall"],
                    update_latency=row["max_update_seconds"] <= LIMITS["max_update_seconds"])
    result.update(criteria=criteria, passes_0b=all(criteria.values()) if row["arm"] in ISOLATED else None)
    return result


def _p(x):
    return "—" if x is None else f"{100*x:.1f}%"


def _num(x, precision=3, signed=False):
    if x is None:
        return "—"
    return f"{x:+.{precision}f}" if signed else f"{x:.{precision}f}"


def _sr(row, name):
    c = row["cohorts"][name]
    return f"{c['successes']}/{c['n']} ({_p(c['sr'])})"


def _paired_values(row, left, right):
    return f"{_p(row[left])} / {_p(row[right])}"


def _cells_table(rows):
    return baseline_metrics._table(
        ["偏移", "臂", "K", "主 OOD SR", "Δ OOD (pp)", "Clean SR", "遗忘 (pp)", "融合 AUROC",
         "探针 AUROC", "OOD Recall", "最慢更新 (s)"],
        [[r["group"], r["arm"], r["k"], _sr(r, "main"), f"{r['ood_gain_pp']:+d}", _sr(r, "clean"),
          f"{r['clean_forgetting_pp']:+d}", _num(r["fused_auroc"]), _num(r["probe_auroc"]),
          _p(r["ood_recall"]), _num(r["max_update_seconds"], 2) if r["k"] else "—"] for r in rows])


def _error_table(rows):
    return baseline_metrics._table(
        ["偏移", "臂", "Clean H-FPR 静态 / ACI", "OOD H-FPR 静态 / ACI", "OOD Recall 静态 / ACI",
         "OOD 失败数 / 健康数", "Clean 健康数"],
        [[r["group"], r["arm"], _paired_values(r, "clean_h_fpr_static", "clean_h_fpr_aci"),
          _paired_values(r, "ood_h_fpr_static", "ood_h_fpr_aci"), _paired_values(r, "ood_recall", "ood_recall_aci"),
          f"{r['cohorts']['main']['failures']} / {r['cohorts']['main']['successes']}", _successes(r, "clean")]
         for r in rows])


def _round_table(labeled):
    return baseline_metrics._table(
        ["阶段", "偏移", "臂", "每轮新增 human_samples (K=1…5)", "每轮 40 步耗时 (s)",
         "有效样本总数", "晚报警数 / 排除样本数", "更新 ≤20 s"],
        [[stage, r["group"], r["arm"], " / ".join(str(v["human_samples"]) for v in r["rounds"]),
          " / ".join(f"{v['seconds']:.2f}" for v in r["rounds"]), r["human_samples"],
          f"{r['late_fragments']} / {r['raw_human_samples']-r['human_samples']}",
          f"{sum(s['seconds'] <= 20 for s in r['rounds'])}/{len(r['rounds'])}"]
         for stage, r in labeled if r["k"]])


def _unit_table(unit):
    rows = []
    for arm in ISOLATED:
        drift = unit.get("drift", {}).get(arm, {}).get("monitor_max_abs")
        stats = unit.get("timings", {}).get(arm, {})
        peak = stats.get("peak_bytes")
        elapsed = stats.get("seconds")
        rows.append([arm, _num(drift, 8), _num(elapsed, 2),
                     _num(peak/2**30, 2) if peak is not None else "—",
                     ("达标" if elapsed <= LIMITS["unit_time_goal_seconds"] else "超时") if elapsed is not None else "—"])
    return baseline_metrics._table(["臂", "5 步后旁路最大漂移", "40 步耗时 (s)", "峰值已分配显存 (GiB)",
                                   "≤25 s 预期"], rows)

def write_reports(rows, noisy_row=None, *, metadata=None, finished=False):
    """Atomically refresh the diagnostic outputs using durable evaluated cells."""
    metadata = dict(metadata or {})
    rows = list(rows)
    groups = list(dict.fromkeys(r["group"] for r in rows))
    cells = _index(rows)
    if len(groups) > 3:
        raise ValueError("Diagnostic protocol has three final groups")
    complete_core = len(groups) == 3 and all((g, a) in cells for g in groups for a in ARMS)
    if finished and (not complete_core or noisy_row is None):
        raise ValueError("A final verdict requires twelve core cells and one Gate 0C cell")
    declared_seal = metadata.get("seal_audit", {})
    if isinstance(declared_seal, dict) and declared_seal.get("sealed_hits", 0) != 0:
        raise ValueError("Data admission audit reports sealed hits")
    enriched = []
    common_clean = None
    for group in groups:
        base = cells[group, "Base"]
        clean_ids = _ids(base, "clean")
        if common_clean is not None and clean_ids != common_clean:
            raise ValueError("Clean retention must use the same ordered instances for all groups")
        common_clean = clean_ids
        for arm in ARMS:
            row = cells.get((group, arm))
            if row is None:
                continue
            _audit_row(row, base)
            enriched.append(dict(row, **_compare(row, base, cells.get((group, "D")))))

    eligible = {a: [r["group"] for r in enriched if r["arm"] == a and r["passes_0b"]] for a in ISOLATED}
    go_arms = [a for a, passed in eligible.items() if len(passed) >= LIMITS["required_groups"]]
    gate0b = "PENDING" if not complete_core else ("GO" if go_arms else "NO-GO")
    selected = select_noisy(rows) if complete_core else None
    noisy = None
    gate0c = "PENDING"
    if noisy_row is not None:
        if selected is None or selected != (noisy_row["group"], noisy_row["arm"]):
            raise ValueError("Gate 0C row differs from pre-specified maximum-gain selection")
        base = cells[selected[0], "Base"]
        _audit_row(noisy_row, base)
        noisy = dict(noisy_row, **_compare(noisy_row, base, cells[selected[0], "D"]))
        noisy.pop("passes_0b")
        noisy.pop("criteria")
        checks = dict(ood_gain=noisy["ood_gain_pp"] >= LIMITS["noisy_ood_gain_pp"],
                      clean_retention=noisy["clean_forgetting_pp"] <= LIMITS["noisy_clean_forgetting_pp"])
        noisy["criteria_0c"] = checks
        gate0c = "GO" if all(checks.values()) else "NO-GO"

    unit = metadata.get("unit_check") or {}
    if not unit and (OUT/"diag_unit_check.json").is_file():
        import json
        unit = json.loads((OUT/"diag_unit_check.json").read_text())
    observed = [unit.get("drift", {}).get(a, {}).get("monitor_max_abs") for a in ISOLATED]
    if finished and not all(x == 0.0 for x in observed):
        raise ValueError("Missing or nonzero five-step feature-drift measurement")
    status = ("GO" if gate0b == gate0c == "GO" else "NO-GO") if finished else "PENDING"
    seal = load_seal()
    monitor = selected_config()
    result = dict(status=status, sealed_hits=0, seal_manifest_sha256=seal.manifest_sha256,
                  completed_core_cells=len(enriched), expected_core_cells=12, thresholds=LIMITS,
                  monitor=dict(kind=monitor["kind"], threshold=monitor["threshold"], alpha=monitor["alpha"],
                               positive_class="terminal failure", fusion_score="preterminal peak of deployed R_t",
                               aci_gamma=baseline_metrics.GAMMA),
                  gate0b=dict(status=gate0b, passing_groups_by_arm=eligible, passing_arms=go_arms),
                  gate0c=dict(status=gate0c, selection_group=selected[0] if selected else None,
                              selection_arm=selected[1] if selected else None, row=noisy),
                  rows=enriched, unit_check=unit,
                  metadata={k: v for k,v in metadata.items() if k != "unit_check"})

    parts = ["# GuardAdapt Gate 0B-Diag 与 Gate 0C-Diag",
             f"**总判定 {status}**。Gate 0B-Diag 为 {gate0b}，Gate 0C-Diag 为 {gate0c}。"
             f"已完成 {len(enriched)}/12 个核心单元和 {int(noisy is not None)}/1 个拟人复核单元。"]
    if complete_core:
        group_text = "，".join(f"{a} 在 {len(v)}/3 组通过" for a, v in eligible.items())
        parts.append(f"{group_text}。通过组要求同一单元同时满足主 OOD 增益、干净保留、融合 AUROC、静态失败召回与更新时延。")
    if noisy:
        parts.append(f"复核取 {selected[0]} 上的 {selected[1]}。AR(1) 抖动训练后的主 OOD 成功 "
                     f"{_sr(noisy,'main')}，比相同初态的 Base {noisy['ood_gain_pp']:+d} pp，"
                     f"Clean 成功 {_sr(noisy,'clean')}，遗忘 {noisy['clean_forgetting_pp']:+d} pp。")
    parts += ["## 主留出与干净保留",
              "每个单元各评测 20 局主 OOD 和 20 局 Clean。Δ OOD 为本臂减同组 Base，遗忘为同组 Base 减本臂。"
              "两项差值均以百分点计。每成功一局影响 5 pp。",
              _cells_table(enriched)]
    switch = metadata.get("noise_switch")
    if isinstance(switch, dict) and "successes" in switch:
        action = "触发替换" if switch["switched"] else "保留原任务"
        parts.append(f"noise40_moka 的 Base 预筛成功 {switch['successes']}/{switch['n']} 局"
                     f"（{_p(switch['sr'])}）。严格大于 40% 才切换，本轮{action}，"
                     f"主表采用 {switch['selected']}。预筛的逐局结果保存在 cells/base/noise40_moka/main/eval.jsonl。")
    parts += ["## 监控指标",
              f"部署监控 {monitor['kind']} 的每局最大风险分用于计算融合 AUROC，冻结阈值为 {monitor['threshold']:.6f}。"
              "AUROC 以终局失败为正例，并列得分按 0.5 计。探针列单独使用进度探针分数。"
              f"静态与 ACI 分别对同一组完整自主轨迹计分。每个单元的 Clean 和 OOD 各自从 α={monitor['alpha']:.2f} 开始，"
              f"只在健康终局揭晓后按 γ={baseline_metrics.GAMMA:.2f} 更新，无裁剪。H-FPR 分母为成功局，失败召回分母为失败局。"
              "对应分母为 0 的比率和缺少任一类别的 AUROC 记为 —。",
              _error_table(enriched)]
    contrasts = []
    for r in enriched:
        if r["arm"] in ISOLATED:
            contrasts.append([r["group"], f"{r['arm']} − D", _num(r["probe_auroc_minus_d"], signed=True),
                              _num(r["fused_auroc_minus_d"], signed=True)])
        elif r["arm"] == "D":
            contrasts.append([r["group"], "D − Base", _num(r["probe_auroc_minus_base"], signed=True),
                              _num(r["fused_auroc_minus_base"], signed=True)])
    parts += ["### 与未隔离 D 的配对初态对照",
              "正值表示左侧臂的 AUROC 较高。每一臂以自身策略产生的终局成败标签计分。",
              baseline_metrics._table(["偏移", "有符号差值", "Δ 探针 AUROC", "Δ 融合 AUROC"], contrasts),
              "## 救场与 GPU 实测",
              "每轮统计新增有效训练样本，单独列出因报警时剩余不足 25 步而剔除的原始样本。"
              "延时报出从第 1 至第 5 次更新的实测值。",
              _round_table([("0B",r) for r in enriched] + ([("0C",noisy)] if noisy else [])),
              "前置计时使用 dev_train 的 Clean 动作作训练代理，回放为空时每步取 12 条示范与 4 条锚定。"
              "上表为相应偏移任务实际救场后的更新时间。",
              _unit_table(unit)]
    if noisy:
        parts += ["## Gate 0C-Diag 拟人复核",
                  "对增益最高的零漂移单元从初始适配器重新收集五次有效救场。增益相同时先取 C，再按预设偏移顺序。"
                  "前六维动作采用 AR(1) 核，系数 0.7、平稳标准差 0.03，并施加一步执行滞后。",
                  "以下三行依次为 Base、自主评测所用的原始 K=5 适配臂，以及抖动与滞后下重新训练的 K=5 臂。",
                  _cells_table([next(r for r in enriched if (r["group"],r["arm"])==(selected[0],"Base")),
                                next(r for r in enriched if (r["group"],r["arm"])==selected),
                                dict(noisy, arm=noisy["arm"]+"（AR）")]),
                  _error_table([dict(noisy, arm=noisy["arm"]+"（AR）")])]
    parts += ["## 放行核对",
              "Gate 0B-Diag 要求同一零漂移臂在至少两个偏移组同时达到 OOD SR 净增 ≥25 pp、"
              "Clean 遗忘 ≤3 pp、实际部署融合 AUROC ≥0.85、静态 OOD 失败召回 ≥70% 且历次更新均 ≤30 s。"
              "前置单测的 ≤25 s 预期和更新的 ≤20 s 优化目标分别核对。"
              "Gate 0C-Diag 沿用 OOD 增益 ≥20 pp、Clean 遗忘 ≤3.5 pp。总 GO 需要 0B 和 0C 同时通过。"
              "此次四臂设计给出基于同初态的 D 对照与 ACI 实测，未估计锚定相对无锚定的独立效应。",
              baseline_metrics._table(["偏移", "臂", "0B 单元", "未通过的条件"],
                    [[r["group"],r["arm"],"通过" if r["passes_0b"] else "未通过",
                      "、".join(CRITERIA_ZH[k] for k,v in r["criteria"].items() if not v) or "—"]
                     for r in enriched if r["arm"] in ISOLATED]),
              f"**sealed_hits = 0**。已对纳入各单元的部署和留出实例核对封存清单。Clean 按 "
              f"`(variant_id, init_index)`，非 Clean 按 `variant_id` 检查，清单标识为 `{seal.manifest_sha256}`。"]
    if isinstance(declared_seal, dict) and "partitions" in declared_seal:
        parts += [f"核验 {declared_seal['planned_entries_checked']} 条计划记录（含预筛与备用噪声候选，"
                  f"跨组共用的 Clean 实例逐组计数）及 {declared_seal['anchor_frames_checked']} 条锚定样本。"
                  "配对 Clean 环境逐项通过封存检查，20 个 Clean 留出初态和种子沿用过夜清单。",
                  baseline_metrics._table(["偏移候选", "部署池初态数", "主留出数", "部署/主留出交集数"],
                      [[g, d["stream_size"], d["n_main"], d["stream_holdout_overlap"]]
                       for g, d in declared_seal["partitions"].items()])]
    if noisy:
        parts.append("Gate 0C 与胜出的 0B 单元共用相同的 20 个留出初态。"
                     "这给出改变救场动作模型后的同初态对照，选取最大增益所引入的选择效应仍在。")
    json_file(OUT / "diag_metrics.json", result)
    with atomic(OUT / "DIAG_SUMMARY.md", "w") as output:
        output.write("\n\n".join(parts)+"\n")
    return result


CRITERIA_ZH = dict(ood_gain="主 OOD 增益", clean_retention="Clean 遗忘", deployed_monitor="融合 AUROC",
                   failure_recall="失败召回", update_latency="更新时延")

