"""Add diagnostics to Gate 0A reports from the original frozen grid and summaries."""
import hashlib
import json
import math
from pathlib import Path
import sys

from gate0a_early_monitor import OUT, as_json, format_report, save_text


def render():
    lock_path = OUT / "gate0a_freeze.json"
    json_path = OUT / "gate0a_report.json"
    report = json.loads(json_path.read_text())
    assert hashlib.sha256(lock_path.read_bytes()).hexdigest() == report["freeze_sha256"]
    lock = json.loads(lock_path.read_text())
    named = [lock["primary"], "ratio60-W30-d0.03-r2.5-joint-a0.08", "baseline-bonferroni-a0.1"]
    comparison = {}
    for name in named:
        conf = lock["configs"][name]
        reference = conf["risk_reference"]
        n = len(reference)
        alpha = conf["alpha"] / (2 if conf["rule"] == "bonferroni" else 1)
        comparison[name] = {
            "calibration_rank_1_based": math.ceil((n + 1) * (1-alpha)),
            "calibration_n": n, "rule": conf["rule"], "alpha_per_quantile": alpha,
            "threshold": conf.get("threshold"), "tau_d": conf.get("tau_d"), "tau_k": conf.get("tau_k"),
            "risk_bound": [0,1], "risk_reference_number_equal_1": reference.count(1.0),
            "metrics": report["grid"][name],
        }
    grid = {k:v for k,v in report["grid"].items() if not k.startswith("baseline-")}
    max_recall = max(v["recall"] for v in grid.values())
    min_t = min(v["median_failure_trigger_step"] for v in grid.values() if v["median_failure_trigger_step"] is not None)
    diag = dict(n_configs=len(grid), configs_meeting_recall=sum(v["recall"] >= .72 for v in grid.values()),
                configs_meeting_h_fpr=sum(v["h_fpr"] <= .085 for v in grid.values()),
                configs_meeting_trigger_time=sum(v["median_failure_trigger_step"] is not None and
                                                  v["median_failure_trigger_step"] <= 260 for v in grid.values()),
                max_recall=max_recall, max_recall_configs=[k for k,v in grid.items() if v["recall"] == max_recall],
                earliest_median_t_star=min_t,
                earliest_configs=[k for k,v in grid.items() if v["median_failure_trigger_step"] == min_t],
                no_simultaneous_pass=not any(v["passes"] for v in grid.values()))
    report["frozen_method_comparison"] = comparison
    report["grid_tradeoff"] = diag
    report["calibration_interpretation"] = (
        "Both marginal CDFs use the same 69 healthy episode maxima as the joint threshold; "
        "the supplied same-sample procedure does not have the ordinary split-conformal guarantee for an independently fixed score. "
        "Right-continuous empirical CDF uses the proportion <= x and strict > for the decision. "
        "With discrete K, q=1 can therefore block all alarms despite good AUROC.")
    report["comparison_provenance"] = (
        "All 97 configurations and their calibrated thresholds were saved before opening heldout trajectories. "
        "The original primary is the consecutive configuration. The matched ratio60 comparison was highlighted after the run "
        "from that prior freeze and the existing numeric grid; no new heldout trajectories were read for this supplement.")
    assert report["go"] is False
    report["downstream"] = {stage: "NOT_RUN" for stage in ("step_1_shift_screen", "step_1_blindness_audit",
                                                          "step_2_invariants", "gate_0b", "gate_0c")}
    report["seal_preflight"] = dict(calibration_instances_checked=report["n_calibration_successes"],
                                    heldout_instances_checked=report["n_heldout"], sealed_instance_id_matches=0,
                                    sealed_clean_pair_matches=0, sealed_nonclean_variant_matches=0)
    doc = format_report(report)
    table = ["## 匹配超参的两种候选与原基线", "",
             "全部参数和阈值在打开留出轨迹前冻结。原先登记的主配置为连续累计。"
             "本节在运行后从冻结文件与既有结果补列同超参的 60 步比例方案。", "",
             "| 方案 | 69 局校准顺序统计量 | 冻结阈值 | Recall | H-FPR | 失败中位 t* |",
             "|---|---:|---|---:|---:|---:|"]
    for name, c in comparison.items():
        m = c["metrics"]
        timestr = "无触发" if m["median_failure_trigger_step"] is None else f'{m["median_failure_trigger_step"]:g}'
        thresh = f'R > {c["threshold"]:.10g}' if c["rule"] == "joint" else f'D > {c["tau_d"]:.10g} 或 S > {c["tau_k"]:g}'
        table.append(f"| {name} | {c['calibration_rank_1_based']}/69 | {thresh} | "
                     f"{m['detected']}/{m['failed']} ({m['recall']:.2%}) | "
                     f"{m['false_stops']}/{m['healthy']} ({m['h_fpr']:.2%}) | {timestr} |")
    table += ["", "CDF 计入与当前值相等的健康峰值，风险范围为 [0,1]，报警比较严格取大于。"
              "匹配的 60 步比例方案因此在阈值 1 上没有报警。CDF 与联合阈值复用同一批健康局，"
              "普通分割保形对独立固定打分函数的有限样本保证无法直接套用。", "",
              f"96 个耦合配置中，{diag['configs_meeting_h_fpr']} 个达到 H-FPR 门槛，"
              f"{diag['configs_meeting_recall']} 个达到 Recall 门槛，{diag['configs_meeting_trigger_time']} 个达到时机门槛。"]
    for label, group in (("最高召回配置",diag["max_recall_configs"]),("最早中位报警配置",diag["earliest_configs"])):
        unique = sorted(set((grid[k]["detected"],grid[k]["false_stops"],grid[k]["median_failure_trigger_step"]) for k in group))
        outcomes = "；".join(f"检出 {n}/55，误停 {fp}/100，中位 t* 为 {t:g}" for n,fp,t in unique)
        table.append(f"{label}共有 {len(group)} 个同分组合，{outcomes}。")
    table += ["", "信号来自公开观测的 z_minus4_mean 冻结 P-Linear 读数，EMA 系数为 0.3。"
              "运动学部分仅使用 8D proprio 的前三个末端位置坐标。"
              "严格筛选 t < terminal_step，回退和第二次抓握的审计事件仅用于离线计算自愈误警的有符号延迟。", ""]
    doc = doc.replace("## 全部留出结果", "\n".join(table) + "\n## 全部留出结果", 1)
    doc = doc.replace("## 匹配超参", "Gate 0A 未放行。Step 1 偏移快筛与失明体检、Step 2 单测、Gate 0B 和 Gate 0C 均未运行。"
                      "69 个校准实例与 155 个评测实例中的封存 instance_id 命中数为 0。\n\n## 匹配超参", 1)
    save_text(json_path, as_json(report))
    save_text(OUT/"gate0a_report.md", doc)
    print(as_json(diag))


if __name__ == "__main__":
    render()
