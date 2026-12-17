"""Calibrate candidates on the frozen 69 successes, then select on the requested 155 M0 rollouts."""
import math
import time

import numpy as np

from guard_adapt.aci_monitor import conformal_threshold
from guard_adapt.gate0a_early_monitor import (
    M0, OUT, PHASE, ROOT, as_json, auroc, digest, load_episode, match_schedule, median, read, save_text,
)
from guard_adapt.gate0a_v2 import Channels, FrozenMonitor, FUSIONS, SINGLES, risk
from guard_adapt.runtime import configure_runtime
from guard_adapt.seal import load_seal
from p2c.common.probes import Readouts


def signals(episodes):
    traces = []
    for ep in episodes:
        ch = Channels()
        frames = [ch.update(int(t), p, x) for t, p, x in zip(ep["t"], ep["p"], ep["state"])]
        traces.append({k: np.asarray([v[k] for v in frames]) for k in frames[0]})
    return traces


def calibrate(traces):
    maxima = {key: np.asarray([max(trace[key]) for trace in traces]) for key in traces[0]}
    candidates = {}
    for kind in SINGLES + FUSIONS:
        base = dict(kind=kind, rule="joint", ema_beta=0.3)
        if kind in FUSIONS:
            second = {"dd_stall": "max_stall", "dd_soft": "soft", "dd_ratio60": "ratio60"}[kind]
            base.update(second_channel=second, d_reference=sorted(maxima["ema_dd"].tolist()),
                        s_reference=sorted(maxima[second].tolist()), midcdf="(n_lt + n_le) / (2*n)")
        reference = sorted(risk(maxima, base).tolist())
        for alpha in ((.10, .12, .15) if kind in SINGLES else (.08, .10, .12, .15)):
            name = f"{kind}@{alpha:.2f}"
            candidates[name] = dict(base, name=name, alpha=alpha, risk_reference=reference,
                                    threshold=conformal_threshold(reference, alpha),
                                    calibration_rank=math.ceil((len(reference) + 1) * (1-alpha)))
    return candidates


def evaluate(episodes, traces, config):
    rows = []
    for ep, trace in zip(episodes, traces):
        scores = risk(trace, config)
        times = ep["t"][scores > config["threshold"]]
        rows.append(dict(id=ep["id"], success=ep["success"], terminal=ep["terminal"],
                         self_recover=ep["recovering"], recovery_onset=ep["recovery_onset"],
                         t_star=int(times[0]) if len(times) else None, peak_risk=float(max(scores))))
    healthy = [r for r in rows if r["success"]]
    failures = [r for r in rows if not r["success"]]
    recovery = [r for r in healthy if r["self_recover"]]
    tp = [r for r in failures if r["t_star"] is not None]
    fp = [r for r in healthy if r["t_star"] is not None]
    rfp = [r for r in recovery if r["t_star"] is not None]
    return dict(n=len(rows), failed=len(failures), healthy=len(healthy), detected=len(tp), false_stops=len(fp),
                recall=len(tp)/len(failures), h_fpr=len(fp)/len(healthy),
                median_failure_trigger_step=median([r["t_star"] for r in tp]),
                median_remaining_steps=median([r["terminal"]-r["t_star"] for r in tp]),
                auroc=auroc([not r["success"] for r in rows], [r["peak_risk"] for r in rows]),
                n_self_recover=len(recovery), n_self_recover_false_stops=len(rfp),
                healthy_self_recover_h_fpr=len(rfp)/len(recovery) if recovery else None,
                healthy_self_recover_median_alarm_delay_steps=median([r["t_star"]-r["recovery_onset"] for r in rfp]),
                threshold=config["threshold"]), rows


def format_report(report):
    old = report["legacy_boundary_check"]
    rows = [
        "# GuardAdapt Gate 0A-v2",
        "",
        f"在 69 局 dev_cal 成功局上校准，在 155 局 old_test_heldout 上评估并选择 "
        f"`{report['selected']}`。该留出集参与了选型。后续使用冻结配置。sealed_hits = {report['sealed_hits']}。",
        "",
        f"原 ratio60 的 69 个健康局中，有 {old['stall_at_1']} 个停滞占比峰值等于 1，"
        f"另有一个回撤通道达到最大秩，合计 {old['risk_at_1']} 个联合峰值等于 1。"
        f"第 {old['rank']} 个顺序统计量等于 1，严格大于 1 的旧实现检出 {old['old_detected']}/55 个失败。",
        "",
        "融合取每个通道健康整局峰值的中秩经验 CDF，再取两通道最大值。"
        "中秩为 (#小于 + 0.5 × #相等) / 69，唯一观测等于 (rank_le − 0.5) / 69。"
        "阈值使用同批健康局的整局风险峰值，秩为 ceil(70 × (1 − α))，严格超过阈值触发。"
        "单通道直接校准回撤或停滞步数。各方案均保留完整 α。", "",
        "进度 EMA 系数为 0.3。纯停滞沿用每次超出已确认进度 0.03 重置的规则。"
        "软积分取 30 步窗口，EMA 增量 ≤ 0.02 时每 5 步加 5，净位移 < 0.05 m 或折返比 > 2.5 时改为加 7.5。"
        "只有进度脱离平缓状态才清零。ratio60 对照沿用原 W30、0.03 m、2.5 参数。", "",
        "| 配置 | 校准阈值 | 检出 / 失败 | Recall | 误报 / 成功 | H-FPR | 失败中位 t* | AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["grid"].items():
        t = m["median_failure_trigger_step"]
        ts = "—" if t is None else f"{t:g}"
        rows.append(f"| {name} | {m['threshold']:.5g} | {m['detected']}/{m['failed']} | {m['recall']:.2%} | "
                    f"{m['false_stops']}/{m['healthy']} | {m['h_fpr']:.2%} | {ts} | {m['auroc']:.3f} |")
    rows.extend(["", "选择规则为留出 H-FPR ≤ 8.5%、Recall ≥ 72% 的候选中优先中位 t* 最早。"
                 "并列时优先 Recall 高、H-FPR 低，再按名称排序。若无候选满足前两项，使用 max_stall@0.10。"
                 "t* 仅统计终局前报警的失败局。该阶段仅选择配置，后续继续。",
                 "", f"回放逐帧核对了所选在线监控器在全部 {report['online_parity_episodes']} 局上的峰值与首次触发步数。"])
    return "\n".join(rows) + "\n"


def main():
    start = time.monotonic()
    configure_runtime()
    manifest_path = PHASE / "splits_v2.json"
    old_path = M0 / "splits.json"
    health = PHASE / "healthy_slope_stats.json"
    weights = M0 / "m0/P-Linear.npz"
    manifest, original = read(manifest_path), read(old_path)
    assert manifest["old_splits_sha256"] == digest(old_path)
    dev = match_schedule(original, "dev_cal", manifest["dev_cal"])
    test = match_schedule(original, "test_heldout", manifest["old_test_heldout"])
    ids = read(health)["episode_ids"]
    assert len(set(ids)) == len(ids) == 69 and len(test) == 155
    calibration = [dev[eid] for eid in sorted(ids)]
    held = [test[eid] for eid in sorted(test)]
    seal = load_seal()
    for row in calibration + held:
        seal.check(row)
    assert not {r["instance_id"] for r in calibration}.intersection(r["instance_id"] for r in held)
    probe = Readouts(weights)
    assert probe.splits_sha256 == digest(old_path)
    cal = [load_episode(r, "dev_cal", probe) for r in calibration]
    assert all(e["success"] for e in cal)
    configs = calibrate(signals(cal))
    lock_path = OUT / "gate0a_v2_calibration.json"
    lock = as_json(dict(calibration_ids=sorted(ids), configs=configs))
    if lock_path.exists() and lock != lock_path.read_text():
        raise RuntimeError("Calibration differs from existing v2 freeze")
    save_text(lock_path, lock)
    print("69 healthy rollouts calibrated; opening 155 prechecked holdouts.", flush=True)
    episodes = [load_episode(r, "test_heldout", probe) for r in held]
    traces = signals(episodes)
    metrics, details = {}, {}
    for name, config in configs.items():
        metrics[name], details[name] = evaluate(episodes, traces, config)
    eligible = [name for name, v in metrics.items() if v["h_fpr"] <= .085 and v["recall"] >= .72]
    selected = min(eligible, key=lambda name: (metrics[name]["median_failure_trigger_step"], -metrics[name]["recall"],
                                               metrics[name]["h_fpr"], name)) if eligible else "max_stall@0.10"
    for ep, row in zip(episodes, details[selected]):
        monitor = FrozenMonitor(configs[selected])
        for t, p, x in zip(ep["t"], ep["p"], ep["state"]):
            monitor.update(int(t), p, x)
        assert monitor.first_alarm == row["t_star"] and monitor.peak_risk == row["peak_risk"]
    oldname = "ratio60-W30-d0.03-r2.5-joint-a0.08"
    prior = read(OUT / "gate0a_freeze.json")["configs"][oldname]
    oldmetrics = read(OUT / "gate0a_report.json")["grid"][oldname]
    assert prior["threshold"] == 1.0 and oldmetrics["detected"] == 0
    assert np.allclose(prior["k_reference"], configs["dd_ratio60@0.08"]["s_reference"], rtol=0, atol=0)
    assert 0 < configs["dd_ratio60@0.08"]["threshold"] < 1
    report = dict(gate="0A-v2", selected=selected, frozen_monitor=configs[selected], metrics=metrics[selected],
                  eligible=eligible, fallback_used=not eligible, grid=metrics, selected_episode_details=details[selected],
                  n_calibration_successes=len(cal), n_heldout=len(episodes), sealed_hits=0, online_parity_episodes=len(episodes),
                  nonblocking=True, selection_uses_old_test_heldout=True, dev_calibration_sha256=digest(lock_path),
                  legacy_boundary_check=dict(stall_at_1=prior["k_reference"].count(1.), risk_at_1=prior["risk_reference"].count(1.),
                                             rank=65, threshold=prior["threshold"], old_detected=oldmetrics["detected"]),
                  input_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                [health, weights, old_path, manifest_path, ROOT/"guard_adapt/gate0a_v2.py",
                                 ROOT/"guard_adapt/calibrate_v2.py", ROOT/"guard_adapt/seal.py",
                                 ROOT/"guard_adapt/gate0a_early_monitor.py",ROOT/"guard_adapt/aci_monitor.py"]},
                  cpu_wall_seconds=time.monotonic()-start)
    save_text(OUT / "gate0a_v2_report.md", format_report(report))
    save_text(OUT / "gate0a_v2_report.json", as_json(report))
    print(selected, as_json(metrics[selected]))


if __name__ == "__main__":
    main()

