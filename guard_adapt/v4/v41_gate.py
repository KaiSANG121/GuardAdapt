"""Compare the four seed-zero methods on completed capped-budget deployments."""
from .decision import budget_complete, combine
from .runtime import OUT, configure, read, write
from guard_adapt.v3.monitor_v3 import GROUPS

METHODS = ("v4.1", "dd_ratio60-dynamic", "Timely-dynamic", "Elapsed-dynamic")
SANITY = ("sanity_light", "sanity_background")


def committed(method, group, seed, target):
    folder = OUT / "streams" / method / group / f"seed-{seed}"
    result = read(folder / "stream.json")
    protocol = read(folder / "protocol.json")
    cell = result["cells"][str(target)]
    assert cell == read(folder / f"k{target}/cell.json")
    assert cell["sealed_hits"] == result["sealed_hits"] == 0
    assert (cell["group"],cell["seed"],cell["method"],cell["target"]) == (group,seed,method,target)
    assert budget_complete(cell, len(protocol["roster"]))
    return cell


def main():
    guard = configure()
    budgets, details, gaps = {}, {}, {}
    for k in (5,10):
        details[str(k)] = {}
        for g in GROUPS:
            details[str(k)][g] = {}
            for m in METHODS:
                c = committed(m,g,0,k)
                details[str(k)][g][m] = dict(main=c["cohorts"]["main"]["sr"], clean=c["cohorts"]["clean"]["sr"],
                        actual_k=c["actual_k"], bill=c["bill"], rohe=c["rohe"], net=c["net_ood_episodes"])
        summary = {m:combine([committed(m,g,0,k) for g in GROUPS]) for m in METHODS}
        budgets[str(k)] = summary
        best = max(v["main"]["mean"] for v in summary.values())
        gaps[str(k)] = 100*(best-summary["v4.1"]["main"]["mean"])
    sanity = {}
    for g in SANITY:
        sanity[g] = {}
        for m in METHODS:
            c = committed(m,g,0,5)
            sana = c["healthy_shadow"]
            sanity[g][m] = dict(call_rate=c["calls_per_deployment"], h_fpr=c["false_calls"]/sana if sana else None,
                  false_calls=c["false_calls"], healthy=sana, calls=c["bill"]["calls"], n_deploy=c["bill"]["n_deploy"],
                  human_steps=c["bill"]["human_steps"], actual_k=c["actual_k"], sr=c["cohorts"]["main"]["sr"])
    rank_ok = min(gaps.values()) < 1.e-9 and max(gaps.values()) <= 2.+1.e-9
    rohe_ok = all(all(b[m]["rohe"] is not None for m in METHODS[:2]) and
                  b["v4.1"]["rohe"] > b["dd_ratio60-dynamic"]["rohe"] for b in budgets.values())
    low_ok = all(all(group[m][key] is not None for m in ("v4.1","Timely-dynamic"))
                 and group["v4.1"][key] < group["Timely-dynamic"][key]
                 for group in sanity.values() for key in ("call_rate","h_fpr"))
    stops = [m for m in METHODS[2:] if all(100*(b[m]["main"]["mean"]-b["v4.1"]["main"]["mean"]) > 2.+1.e-9
                                              for b in budgets.values())]
    status = "STOP" if stops else "PASS" if rank_ok and rohe_ok and low_ok else "CONTINUE_BY_STOP_RULE"
    gate = dict(status=status, phase_c_released=not stops, checks=dict(rank=rank_ok,rohe=rohe_ok,low_shift=low_ok),
                stop_comparators=stops, gap_pp=gaps, by_budget=budgets, by_group=details, sanity=sanity,
                sealed_hits=guard.sealed_hits)
    lines = ["# GuardAdapt v4.1 · Seed-0 门控","",f"**{status}**。E2 在查看 155 局 Dev 监控对照后锁定。",
             "", "主 Dev 的四组等权。K 为有效更新上限。ROHE 按各预算的 OOD 净增成功局数除以全部救场步数。",
             "", "| K | 方法 | OOD SR | Clean SR | calls | 人工步数 | ROHE |","|---:|---|---:|---:|---:|---:|---:|"]
    for k,b in budgets.items():
        for m,v in b.items():
            lines.append(f"| {k} | {m} | {v['main']['mean']:.2%} | {v['clean']['mean']:.2%} | {v['calls']} | {v['human_steps']} | {v['rohe']} |")
    lines += ["","两项预算分别比较 ROHE。两个低偏移组分别比较求助率与反事实健康误报率。",
              f"排名条件 {rank_ok}，ROHE 条件 {rohe_ok}，低偏移条件 {low_ok}。两个预算均领先 v4.1 超过 2 个百分点的对照为 {', '.join(stops) or '无'}。",
              "中间情形按指定的唯一停机条件继续，并保留未达标项。","","| 组 | K | 方法 | 实际 K | OOD | Clean | calls | 人工步数 | ROHE |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for k,groups in details.items():
        for g,methods in groups.items():
            for m,v in methods.items():
                lines.append(f"| {g} | {k} | {m} | {v['actual_k']} | {v['main']:.1%} | {v['clean']:.1%} | {v['bill']['calls']} | {v['bill']['human_steps']} | {v['rohe']} |")
    lines += ["","| 低偏移组 | 方法 | 求助/部署 | 误报/反事实健康 | 人工步数 |","|---|---|---:|---:|---:|"]
    for g,methods in sanity.items():
        for m,v in methods.items():
            lines.append(f"| {g} | {m} | {v['calls']}/{v['n_deploy']} | {v['false_calls']}/{v['healthy']} | {v['human_steps']} |")
    write(OUT/"PHASE_B_SEED0_GATE.md","\n".join(lines)+"\n")
    write(OUT/"phase_b_seed0_gate.json",gate)
    return gate
