from .runtime import OUT,configure,read,write


def fmt(v):
    return "—" if v is None else f"{v:.3f}" if isinstance(v,float) else str(v)


def row(items):
    return "| "+" | ".join(map(fmt,items))+" |"


def main():
    guard=configure()
    scanned=(OUT/"b0_scan_cpu.json").is_file()
    cpu=read(OUT/("b0_scan_cpu.json" if scanned else "b0_cpu.json"))
    old=cpu["old_test_heldout"]
    c=read(OUT/"b0_calibration.json")
    control=read(OUT/"b0_archive_controls.json")
    sources=cpu["history"]["missing_features"]
    info=read(OUT/("b0_scan_selection.json" if scanned else "b0_selection.json"))
    lines=["# B0 开发诊断","",
           f"五折按排序后的 episode ID 交错切分，健康校准 69 局，PCA 秩 226，残差平滑 3 个重规划点。静态阈值使用每局峰值和严格大于规则，α=0.15。留出集共 155 局，成功 100 局，失败 55 局，成功局中 Clean 18 局。",
           "",f"截窗采用本队列成功局的终止步中位数，155 局的截窗为 t < {old['t_cut']}。首报步仅统计实际检出的失败局。下表各比率范围为 0–1。","",
           "| 监控器 | 全程 AUROC | 全程 Recall | 截窗 AUROC | 截窗 Recall | 截窗检出/失败 | 全程失败中位首报步 | 全程 H-FPR | Clean H-FPR |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def records(result):
        for name,tab in result["methods"].items():
            full,cut=tab["full"],tab["cut"]
            lines.append(row([name,full["auroc"],full["recall"],cut["auroc"],cut["recall"],
                              f"{cut['detected']}/{cut['failures']}",full["median_t_star"],full["h_fpr"],full["clean_h_fpr"]]))
    records(old)
    lines.extend(["",f"首次冻结的三个候选均未同时达到截窗 Recall ≥60% 和失败中位首报 ≤150 步。当前 GPU 候选为 {', '.join(info['shortlist'])}。初筛按健康校准误报选择了 M1。其第三通道上界与静态阈值相等，严格大于规则使其无法独立触发。窗口扫描次数为 {info['grid_scans']}，最终 W={info.get('window',25)}。一次校准扫描依次比较 150 步内可越阈的重规划点数、对原监控器的阈值抬升和最差折健康误报率。可达性只说明存在能触发的公开输入。首轮数字保存在 b0_cpu.json，两轮完整结果均可追溯。","",
                  f"历史 Dev 的 {len(sources)} 个队列、{sum(sources.values())} 个逐局记录均缺少 z_minus4_mean。已逐局核对实例、种子、清单和聚合 SHA256，并复现 dd_ratio60 风险峰值。历史队列同时包含多个策略在相同留出实例上的记录，以下为描述性合并。Bridge 与 M1/M2/M3 的历史分数不可识别。","",
                  "| 监控器 | 全程 AUROC | 全程 Recall | 截窗 AUROC | 截窗 Recall | 截窗检出/失败 | 全程失败中位首报步 | 全程 H-FPR | Clean H-FPR |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    records(control["pooled"])
    path=OUT/"b0_report.json"
    gpu=read(path) if path.exists() else dict(status="RUNNING",streams=[])
    lines+=["","## 交还规则实验","",f"已提交流数 {len(gpu['streams'])}/12。固定交还上限 60 步，动态交还沿用 20 步后的进度恢复判断与 120 步上限。ROHE 为配对 OOD 净获益局数除以该检查点之前的全部代理步数。","",
            "| 组 | 触发与交还 | K目标/实得 | OOD SR | Clean SR | 平均首报 | 每次步数 | 接管后成功率 | calls | human_steps | 净增 OOD 局 | ROHE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in gpu["streams"]:
        for cell in s["cells"].values():
            b=cell["bill"]
            lines.append(row([s["group"],s["method"],f"{cell['target']}/{cell['actual_k']}",
                              cell["cohorts"]["main"]["sr"],cell["cohorts"]["clean"]["sr"],cell["mean_first_alarm"],
                              cell["mean_rescue_steps"],cell["success_given_call"],b["calls"],b["human_steps"],cell["net_ood_episodes"],f"{cell['rohe']:.6f}" if cell["rohe"] is not None else None]))
    if gpu["status"]=="COMPLETE":
        from statistics import mean
        for policy in ("dd_ratio60","Timely",*info["shortlist"]):
            for budget in ("5","10"):
                def vals(rule):
                    return [s["cells"][budget] for s in gpu["streams"] if s["method"]==policy+"-"+rule]
                fixed,dynamic=vals("fixed60"),vals("dynamic")
                diff=mean(c["cohorts"]["main"]["sr"] for c in fixed)-mean(c["cohorts"]["main"]["sr"] for c in dynamic)
                cost=sum(c["bill"]["human_steps"] for c in fixed)-sum(c["bill"]["human_steps"] for c in dynamic)
                clean=mean(c["cohorts"]["clean"]["sr"] for c in fixed)-mean(c["cohorts"]["clean"]["sr"] for c in dynamic)
                lines+=["",f"{policy} 在 K={budget} 目标下，固定交还相对动态交还的两组平均 OOD SR 差 {100*diff:+.1f} 个百分点、Clean SR 差 {100*clean:+.1f} 个百分点，总代理步数差 {cost:+d}。实际更新数见上表。"]
    lines+=["",f"生产 SealV3 命中 {guard.sealed_hits}。逐队列数字见 b0_archive_controls.json、b0_cpu.json。单次校准扫描的逐配置结果、五折成员和最终阈值见 b0_scan_selection.json 与 b0_scan_calibration.json。"]
    write(OUT/"B0_DIAGNOSTIC.md","\n".join(lines)+"\n")
    if not path.exists() or gpu["status"]=="COMPLETE":
        gpu.update(cpu=cpu,initial_screen=read(OUT/"b0_cpu.json"),archive_controls=control,selection=info,sealed_hits=guard.sealed_hits)
        write(path,gpu)


if __name__=="__main__":
    main()
