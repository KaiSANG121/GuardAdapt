"""Single-pass Dev replay after the calibration-only E-Guard selection has committed."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .runtime import OUT, V3, configure, read, write

CANDIDATES = ("E1", "E2", "E3")
CONTROLS = ("dd_ratio60", "M3", "Bridge-PCA", "Elapsed")
METHODS = (*CANDIDATES, *CONTROLS)
LIMITS = (
    ("cut", "recall", ">=", .55),
    ("full", "recall", ">=", .88),
    ("full", "median_t_star", "<=", 180),
    ("full", "clean_h_fpr", "<=", .10),
    ("full", "h_fpr", "<=", .13),
    ("full", "auroc", ">=", .94),
)
NAMES = {
    "cut.recall": "截窗失败召回率",
    "full.recall": "全程失败召回率",
    "full.median_t_star": "失败局中位首报步",
    "full.clean_h_fpr": "Clean 健康误报率",
    "full.h_fpr": "总体健康误报率",
    "full.auroc": "全程 AUROC",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(metrics):
    checks = {}
    for stage, field, relation, limit in LIMITS:
        value = metrics[stage][field]
        passed = value is not None and (value >= limit if relation == ">=" else value <= limit)
        checks[f"{stage}.{field}"] = dict(value=value, relation=relation, limit=limit, passed=bool(passed))
    return checks


def replay_one(row, guard, probe, bridge, legacy, cfg):
    from . import b0_cpu, eguard, monitor
    from .scan import with_window
    from guard_adapt.v3.baselines.timelydagger_pca import smooth

    ep = b0_cpu.episode(row, "test_heldout", probe, guard)
    err = smooth(bridge.errors(ep["z"]))
    table = eguard.scores(ep["t"], ep["features"], err, cfg)
    baseline = monitor.scores(ep["t"], with_window(ep, legacy["window"])["features"], err, legacy)
    traces = {k: table[k] for k in CANDIDATES} | {k: baseline[k] for k in CONTROLS}
    assert len(ep["t"]) > 0
    assert all(v.shape == ep["t"].shape and np.isfinite(v).all() for v in traces.values())
    return dict(id=row["id"], t=ep["t"].tolist(), steps=ep["steps"], success=ep["success"],
                clean=ep["clean"], scores={k: v.tolist() for k, v in traces.items()})


def evaluate(guard, selection, calibration_file, selection_sha, cache):
    from . import b0_cpu
    from guard_adapt.v3.baselines.timelydagger_pca import Bridge
    from p2c.common.probes import Readouts

    assert digest(calibration_file) == selection["calibration_sha256"]
    for name in ("eguard.py", "eguard_calibrate.py"):
        assert digest(Path(__file__).with_name(name)) == selection["source_sha256"][name]
    cfg = read(calibration_file)
    selected = selection["selected"]
    assert cfg["selected"] == selected and selected in CANDIDATES
    assert all(len(cfg[k]["reference"]) == 69 for k in CANDIDATES)
    legacy_path = OUT / "b0_scan_calibration.json"
    legacy = read(legacy_path)
    bridge_path = V3 / "phase2b_baselines/bridge_pca.npz"
    assert digest(bridge_path) == legacy["bridge_sha256"] == cfg["bridge_sha256"]
    manifest = read(b0_cpu.PHASE / "splits_v2.json")
    held = manifest["old_test_heldout"]
    assert len(held) == len({r["id"] for r in held}) == 155
    fitted = {eid for fold in cfg["folds"] for eid in fold}
    fitted_instances = {r["instance_id"] for r in manifest["dev_cal"] if r["id"] in fitted}
    assert len(fitted) == 69 and fitted_instances.isdisjoint(r["instance_id"] for r in held)
    probe = Readouts(b0_cpu.M0 / "P-Linear.npz")
    bridge = Bridge.load()

    cache.mkdir(exist_ok=True, parents=True)
    provenance = dict(selection=selection_sha, calibration=digest(calibration_file),
                      legacy=digest(legacy_path), bridge=legacy["bridge_sha256"],
                      probe=digest(b0_cpu.M0 / "P-Linear.npz"), roster=[r["id"] for r in held])
    source_file = cache / "source.json"
    if source_file.exists():
        assert read(source_file) == provenance, "Unfinished replay uses a different calibration or roster"
    else:
        write(source_file, provenance)

    rows = []
    for i, r in enumerate(held):
        guard.check(r)
        receipt = cache / f"{i:03d}.json"
        if receipt.is_file():
            trace = read(receipt)
        else:
            trace = replay_one(r, guard, probe, bridge, legacy, cfg)
            write(receipt, trace)
        assert trace["id"] == r["id"]
        rows.append(dict(trace, t=np.asarray(trace["t"]),
                         scores={k: np.asarray(trace["scores"][k]) for k in METHODS}))
    thresholds = {k: cfg[k] for k in CANDIDATES} | {k: legacy[k] for k in CONTROLS}
    result = b0_cpu.measure(rows, thresholds, methods=METHODS)
    assert result["t_cut"] == 248.5
    full = result["methods"][selected]["full"]
    assert (full["failures"], full["healthy"], full["clean_healthy"]) == (55, 100, 18)
    old = read(OUT / "b0_scan_cpu.json")["old_test_heldout"]
    assert all(result["methods"][k] == old["methods"][k] for k in CONTROLS), "Legacy control mismatch"
    checks = gate(result["methods"][selected])
    passed = all(c["passed"] for c in checks.values())
    assert guard.sealed_hits == 0
    return dict(status="PASS" if passed else "FAIL", phase_b_released=passed, selected=selected,
                parameters=cfg["params"], calibration_sha256=provenance["calibration"],
                selection_sha256=selection_sha, old_test_heldout=result, heldout_episodes_read=len(rows),
                selected_tau=thresholds[selected]["tau"], gate=checks,
                controls_match_frozen_b0=True, sealed_hits=guard.sealed_hits)


def calibration_summary(selection):
    groups = {}
    for name in CANDIDATES:
        trials = [t for t in selection["trials"] if t["name"] == name]
        if not trials:
            continue
        groups[name] = dict(configurations=len(trials), eligible=sum(t["eligible"] for t in trials),
                            healthy=trials[0]["healthy"], clean=trials[0]["clean"],
                            healthy_false_range=[min(t["false_alarms"] for t in trials), max(t["false_alarms"] for t in trials)],
                            clean_false_range=[min(t["clean_false_alarms"] for t in trials), max(t["clean_false_alarms"] for t in trials)])
        if all("early_clean_false_alarms" in t for t in trials):
            counts = [t["early_clean_false_alarms"] for t in trials]
            groups[name]["early_clean_false_range"] = [min(counts), max(counts)]
    return groups


def archive_v0(final, md):
    old = read(final)
    assert old["status"] == "FAIL" and old["selected"] is None and old["reason"] == "no_feasible_candidate"
    assert old["heldout_episodes_read"] == old["sealed_hits"] == 0 and old["old_test_heldout"] is None
    old_sel = old["selection_sha256"]
    assert old_sel in md.read_text()
    archived = {}
    for path, new_name in [(final, "b0_eguard_cpu_infeasible_v0.json"), (md, "B0_EGUARD_CPU_INFEASIBLE_V0.md")]:
        target = OUT / new_name
        if not target.is_file():
            write(target, path.read_text())
        assert target.read_bytes() == path.read_bytes()
        archived[new_name] = digest(target)
    return old_sel, archived


def render(result):
    lines = ["# Phase A · E-Guard 开发集门控", ""]
    if result.get("reuses_development_comparison"):
        lines += ["上轮预选的 E3 在本队列通过 4/6 项。查看同批 155 局的全部候选表现后，本轮按指定的固定参数选用 E2。本次同队列复算用于 Dev 放行。", ""]
    if result["selected"] is None:
        lines += ["**FAIL。五折健康误报筛选未产生可锁定的配置，Phase B 已停止。**", "",
                  "155 局 old_test_heldout 读取数为 0。各配置的校准结果见 b0_eguard_selection.json。"]
    else:
        held = result["old_test_heldout"]
        chosen = result["selected"]
        gate_line = "通过六项门槛，放行 Phase B" if result["phase_b_released"] else "未通过全部门槛，停止于 Phase A"
        lines += [f"**{result['status']}。锁定的 {chosen} {gate_line}。**", "",
                  f"old_test_heldout 共 {held['n']} 局，失败 55 局，成功 100 局，其中 Clean 成功 18 局。"
                  f"截窗取成功局中位终止步之前的重规划点（t < {held['t_cut']}）。"
                  "首报步的中位数只计全程检出的失败局。报警采用严格大于冻结阈值的判定。", "",
                  "| 监控器 | 截窗检出/失败 | 截窗 Recall | 全程检出/失败 | 全程 Recall | 中位首报步 | Clean H-FPR | 总体 H-FPR | 全程 AUROC |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in METHODS:
            full, cut = (held["methods"][name][s] for s in ("full", "cut"))
            time = full["median_t_star"] if full["median_t_star"] is not None else "—"
            label = f"**{name}（锁定）**" if name == chosen else name
            lines += [f"| {label} | {cut['detected']}/{cut['failures']} | {cut['recall']:.1%} | "
                      f"{full['detected']}/{full['failures']} | {full['recall']:.1%} | {time} | "
                      f"{full['clean_h_fpr']:.1%} | {full['h_fpr']:.1%} | {full['auroc']:.4f} |"]
        lines += ["", f"## {chosen} 放行判定", "", "| 门控指标 | 实测 | 门槛 | 结果 |", "|---|---:|---:|---|"]
        for key, c in result["gate"].items():
            def display(v):
                if v is None:
                    return "—"
                if key.endswith(("recall", "h_fpr")):
                    return f"{v:.1%}"
                return f"{v:.4f}" if key.endswith("auroc") else str(v)
            symbol = "≥" if c["relation"] == ">=" else "≤"
            verdict = "PASS" if c["passed"] else "FAIL"
            lines += [f"| {NAMES[key]} | {display(c['value'])} | {symbol} {display(c['limit'])} | {verdict} |"]
        params = result["parameters"]
        lines += ["", f"冻结参数为 ρ={params['rho']}、λ={params['lam']}、t₀={params['t0']}、T_cap={params['cap']}。"
                  f"{chosen} 的联合阈值为 {result['selected_tau']:.6f}。"
                  "四个对照的两种测量窗口逐项复现历史 B0 结果。"]
    version = result.get("clean_gate_version", 0)
    rule = ("采用修订后的三个条件。总体 OOS 健康误报率 ≤16%，早警通道在 Clean 的误报数为 0，"
            "联合通道的 Clean 误报率 ≤15%。" if version == 1 else
            "采用最初的两个条件。总体 OOS 健康误报率 ≤16%，联合通道的 Clean 误报数为 0。")
    lines += ["", "## 健康校准五折结果", "", rule + "表中范围为网格内最小至最大误报局数。", "",
              "| 候选 | 配置数 | 可行配置 | 总体误报 / 健康局 | 联合 Clean 误报 / 健康局 | 早警 Clean 误报 / 健康局 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, group in result["calibration_cv"].items():
        hlo, hhi = group["healthy_false_range"]
        clo, chi = group["clean_false_range"]
        early = group.get("early_clean_false_range")
        text = f"{early[0]}–{early[1]} / {group['clean']}" if early else "未单列"
        lines += [f"| {name} | {group['configurations']} | {group['eligible']} | "
                  f"{hlo}–{hhi} / {group['healthy']} | {clo}–{chi} / {group['clean']} | {text} |"]
    if "clean_alarm_attribution" in result:
        attribution = result["clean_alarm_attribution"]
        train = attribution["train"]
        def rank(value):
            numerator = round(value * train)
            return f"{numerator}/{train} ({value:.4f})" if abs(numerator - value * train) < 1e-10 else f"{value:.4f}"
        limits = "、".join(rank(v) for v in attribution["joint_thresholds"])
        fold = attribution["fold"]
        alarms = attribution["healthy_clean_alarms"]
        lines += ["", "## Clean 健康误报归因", "",
                  f"在第 {fold+1} 折（从 0 编号为 {fold}）复核 {attribution['configs']} 个配置。"
                  f"这一折以 {train} 局拟合，在 {attribution['validation']} 局验证。"
                  f"联合阈值为 {limits}。DD 指经健康局峰值经验 CDF 映射的 dd_ratio60 通道。", "",
                  "| Clean 健康局 | 成功终止步 | DD 首次越阈步 | 早警首次越阈步 | DD 峰值 | 有此结果的配置数 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for ep in alarms:
            for obs in ep["outcomes"]:
                dd_first = obs["dd_first"] if obs["dd_first"] is not None else "全程未越阈"
                early_first = obs["early_first"] if obs["early_first"] is not None else "全程未越阈"
                lines += [f"| {ep['id']} | {ep['terminal_steps']} | {dd_first} | {early_first} | "
                          f"{rank(obs['dd_peak'])} | {obs['config_count']} |"]
        if alarms and all(sum(o["config_count"] for o in e["outcomes"] if o["early_first"] is None
                              and o["dd_first"] is not None) == attribution["configs"] for e in alarms):
            lines += ["", f"在预定网格的全部配置中，这 {len(alarms)} 局的误报均由 DD 通道触发。"
                      "早警通道在它们成功终止前始终低于或等于联合阈值。"]
    if "prior_phase_a" in result:
        prior = result["prior_phase_a"]
        lines += ["", "初版筛选在读取任何留出轨迹前停止。旧版选择、逐折误报归因和报告已按原始字节归档。", ""]
        for name, sha in prior["files"].items():
            lines += [f"- {name} · SHA256 `{sha}`"]
    lines += ["", f"选择记录 SHA256 为 `{result['selection_sha256']}`。生产 SealV3 命中 {result['sealed_hits']}。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attach-attribution", action="store_true",
                        help="Merge the JSON stdout of eguard_attribution for the existing failed selection")
    parser.add_argument("--archive-v0", action="store_true",
                        help="Archive the unmodified, pre-heldout v0 CPU report and exit")
    args = parser.parse_args()
    guard = configure()
    lock = OUT / "runtime/eguard_replay.lock"
    cache = OUT / "runtime/eguard_replay"
    final = OUT / "b0_eguard_cpu.json"
    md = OUT / "B0_EGUARD_CPU.md"
    selection_path = OUT / "b0_eguard_selection.json"
    with lock.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        selection = read(selection_path)
        selection_sha = digest(selection_path)
        if args.archive_v0:
            old_sha, files = archive_v0(final, md)
            assert old_sha == selection_sha or old_sha == selection["prior_audit"]["sha256"]
            print("Archived pre-heldout v0", files, flush=True)
            return
        result = read(final) if final.is_file() else None
        archived = None
        if result is not None and result["selection_sha256"] != selection_sha and selection.get("archived_e3"):
            assert result == read(OUT / "b0_eguard_cpu_e3_v1.json") and result["selected"] == "E3"
            for name, sha in selection["archived_e3"].items():
                assert digest(OUT / name) == sha
            result = None
        if result is not None and result["selection_sha256"] != selection_sha:
            assert selection["clean_gate_version"] == 1
            old_sha, files = archive_v0(final, md)
            old_name = selection["prior_audit"]["file"]
            assert old_name == "b0_eguard_selection_infeasible_v0.json"
            assert selection["prior_audit"]["sha256"] == old_sha == digest(OUT / old_name)
            archived = dict(selection_sha256=old_sha, files={old_name: old_sha, **files})
            result = None
        if result is None:
            if selection["status"] == "no_feasible_candidate":
                assert selection["selected"] is None
                result = dict(status="FAIL", phase_b_released=False, selected=None, gate={},
                              reason="no_feasible_candidate", selection_sha256=selection_sha,
                              old_test_heldout=None, heldout_episodes_read=0, sealed_hits=guard.sealed_hits)
            else:
                assert selection["status"] == "locked"
                result = evaluate(guard, selection, OUT / "b0_eguard_calibration.json", selection_sha, cache)
            if "archived_e3" in selection:
                old_result = read(OUT / "b0_eguard_cpu_e3_v1.json")
                assert result["old_test_heldout"] == old_result["old_test_heldout"]
                result.update(selection_revision=selection["selection_revision"], archived_e3=selection["archived_e3"],
                              reuses_development_comparison=True)
            result["calibration_cv"] = calibration_summary(selection)
            result["clean_gate_version"] = selection.get("clean_gate_version", 0)
            if archived is not None:
                result["prior_phase_a"] = archived
            write(final, result)
        if args.attach_attribution:
            assert result["reason"] == "no_feasible_candidate" and result["heldout_episodes_read"] == 0
            diag = json.load(sys.stdin)
            assert diag["selection_sha256"] == selection_sha and diag["sealed_hits"] == guard.sealed_hits == 0
            fold = diag["fold"]
            receipts = [t["folds"][fold] for t in selection["trials"]]
            assert diag["configs"] == len(receipts) and diag["validation"] == len(selection["folds"][fold])
            assert set(diag["joint_thresholds"]) == {r["tau"] for r in receipts}
            assert all(r["fold"] == fold for r in receipts)
            counts = {}
            for ep in diag["healthy_clean_alarms"]:
                assert ep["id"] in selection["folds"][fold] and ep["id"] not in counts
                n = sum(o["config_count"] for o in ep["outcomes"])
                assert n == sum(ep["id"] in r["alarm_ids"] for r in receipts)
                counts[ep["id"]] = n
            assert sum(counts.values()) == sum(r["clean_false_alarms"] for r in receipts)
            diag["source_sha256"] = digest(Path(__file__).with_name("eguard_attribution.py"))
            if result.get("clean_alarm_attribution") != diag:
                result["clean_alarm_attribution"] = diag
                write(final, result)
        markdown = render(result)
        if not md.exists() or md.read_text() != markdown:
            write(md, markdown)
        if cache.is_dir():
            for name in ["source.json", *(f"{i:03d}.json" for i in range(155))]:
                (cache / name).unlink(missing_ok=True)
            cache.rmdir()
        print(f"Phase A {result['status']}; released={result['phase_b_released']}", flush=True)


if __name__ == "__main__":
    main()
