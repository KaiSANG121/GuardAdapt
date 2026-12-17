"""Write the development validation handoff from the two completed locks."""
from guard_adapt.v3.phase3.phase3_seal import V3, read, write
from .dev_runtime import isolate_io


def main():
    isolate_io()
    out = V3 / "phase3_fair_dev"
    flow = read(out / "flowdagger_fair_lock.json")
    timely = read(out / "timelydagger_fair_lock.json")
    assert flow["status"] == timely["status"] == "PASS"
    assert flow["sealed_hits"] == timely["sealed_hits"] == 0
    cfg, online = flow["locked_configuration"], flow["online"]
    lines = ["# GuardAdapt Phase 3 · 开发集锁参", "", "## FlowDAgger-Fair", "",
             "|指标|结果|", "|---|---:|"]
    for d, inv in flow["inversion"]["rules"].items():
        lines.append(f"|{d} 维推理规则的物理动作往返 MAE（8 条样本）|{inv['pooled_physical_mae']:.8f}|")
    lines.extend([f"|锁定预测维数|{cfg['dimensions']}|",
                  f"|学习率、步数、prior 系数|{cfg['lr']}、{cfg['steps']}、{cfg['prior']}|",
                  f"|开发验证 MSE（前 7 维）|{flow['validation_first7_mse']:.6f}|",
                  f"|历史版开发验证 MSE（前 7 维）|{flow['original_tuned_first7_mse']:.6f}|"])
    for name, q in online["cohorts"].items():
        for kind, field in (("公平版","sr"),("历史版","old_sr")):
            a = q[field]
            lines.append(f"|{kind} K=5 {name} 成功数 / 局数|{a['numerator']} / {a['denominator']}|")
    for axis, a in flow["conditioning"]["summary"].items():
        lines.append(f"|{axis} 扰动后前七维输出平均绝对变化（公平版 / 历史版）|"
                     f"{a['fair_mean_abs_delta']:.6g} / {a['old_mean_abs_delta']:.6g}|")
    lines.extend([f"|每次更新平均秒数|{online['mean_update_seconds']:.2f}|",
                  f"|峰值训练 / 评测显存 GiB|{online['peak_training_GiB']:.2f} / {online['peak_evaluation_GiB']:.2f}|",
                  "",f"pi05 主干可训练参数为 0，主干梯度均为 None。训练前后 SHA256 均为 {flow['backbone_before_sha256']}。",
                  "空间网格反射与同图换指令衡量预测头对各输入的灵敏度。逐任务 Clean 成功数和反射网格 MSE 见 Flow 锁文件。",
                  "", "## TimelyDAgger-Fair", "",
                  f"初值 {timely['config']['tau_0']:.8f}，锁定 β={timely['config']['beta']}。"
                  "误报与漏报使用干预前同一策略、实例与随机种子的自主执行对照。","",
                  "|β|场景|报警 / 局数|首次报警局|误报 / 自主成功|漏报 / 自主失败|最终阈值|失败后抬阈次数|",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for beta, candidate in timely["candidates"].items():
        for group, res in candidate["groups"].items():
            lines.append(f"|{beta}|{group}|{res['calls']}/{res['episodes']}|{res['first_call_episode'] or '—'}|"
                         f"{res['false_positives']}/{res['autonomous_healthy']}|{res['false_negatives']}/{res['autonomous_failed']}|"
                         f"{res['tau_final']:.3f}|{res['failed_episode_raises']}|")
    for group, q in timely["selected_dev"].items():
        lines.extend(["",f"### {group} · 锁定 β 的逐局轨迹","","|局|首次报警步|最终成功|反馈|阈值前 → 后|",
                      "|---:|---:|---:|---|---|"])
        for r in q["trace"]:
            alarm = "—" if r["first_alarm"] is None else r["first_alarm"]
            lines.append(f"|{r['episode']}|{alarm}|{int(r['success'])}|{r['timing_reason']}|"
                         f"{r['threshold_before']:.3f} → {r['threshold_after']:.3f}|")
    probe = out / "flow_probe/FLOW_PROBE_REPORT.md"
    if probe.exists():
        lines.extend(["", probe.read_text().replace("# FlowDAgger 开发集探针", "## FlowDAgger-Fair 位置与指令辨别验证", 1)])
    lines.extend(["", "开发集 SealV3 命中数为 0。",""])
    write(out / "DEV_VALIDATION.md", "\n".join(lines).encode())


if __name__ == "__main__":
    main()
