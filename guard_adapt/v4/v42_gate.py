"""Adjudicate seed zero using only committed evidence for the six rosters."""
from guard_adapt.v3.monitor_v3 import GROUPS
from .runtime import OUT,configure,write
from .v41_gate import committed, SANITY
from .decision import combine

METHODS=("v4.2","dd_ratio60-dynamic","Timely-dynamic","Elapsed-dynamic")


def main():
    guard=configure()
    by_budget,by_group,sanity={},{},{}
    gaps=[]
    for k in (5,10):
        kk=str(k)
        by_group[kk]={g:{} for g in GROUPS}
        by_budget[kk]={}
        for method in METHODS:
            cells=[committed(method,g,0,k) for g in GROUPS]
            by_budget[kk][method]=combine(cells)
            for cell in cells:
                by_group[kk][cell["group"]][method]=dict(k=cell["actual_k"],main=cell["cohorts"]["main"]["sr"],
                    clean=cell["cohorts"]["clean"]["sr"],bill=cell["bill"],rohe=cell["rohe"],
                    first_alarm=cell["mean_first_alarm"],rescue_success=cell["success_given_call"],
                    rejected_steps=cell.get("pv_rejected_human_steps",0),fallback_steps=cell.get("fallback_human_steps",0))
        rates=[by_budget[kk][m]["main"]["mean"] for m in METHODS]
        gaps.append(100*(max(rates)-rates[0]))
    for group in SANITY:
        sanity[group]={}
        for m in METHODS:
            c=committed(m,group,0,5)
            healthy=c["healthy_shadow"]
            sanity[group][m]=dict(calls=c["bill"]["calls"],deploy=c["bill"]["n_deploy"],call_rate=c["calls_per_deployment"],
                false=c["false_calls"],healthy=healthy,h_fpr=c["false_calls"]/healthy if healthy else None,
                steps=c["bill"]["human_steps"],sr=c["cohorts"]["main"]["sr"])
    rank=min(gaps)<1e-9 and max(gaps)<=2.+1e-9
    rohe=all(b[METHODS[0]]["rohe"] is not None and b[METHODS[1]]["rohe"] is not None and
             b[METHODS[0]]["rohe"]>b[METHODS[1]]["rohe"] for b in by_budget.values())
    low=all(g[METHODS[0]][k] is not None and g[METHODS[2]][k] is not None and g[METHODS[0]][k]<g[METHODS[2]][k]
            for g in sanity.values() for k in ("call_rate","h_fpr"))
    stops=[m for m in METHODS[2:] if all(100*(b[m]["main"]["mean"]-b[METHODS[0]]["main"]["mean"])>2.+1e-9 for b in by_budget.values())]
    status="STOP" if stops else "PASS" if rank and rohe and low else "HOLD"
    result=dict(status=status,phase_c_released=status=="PASS",stop_comparators=stops,
                checks=dict(rank=rank,rohe=rohe,low_shift=low),gap_pp=dict(zip(("5","10"),gaps)),
                by_budget=by_budget,by_group=by_group,sanity=sanity,sealed_hits=guard.sealed_hits)
    def decimal(v):
        return "—" if v is None else f"{v:.4f}"
    lines=["# GuardAdapt v4.2 · Seed-0 门控","",f"**{status}**。四组主 Dev 等权汇总，K 为有效更新上限。",
           "", "| K | 方法 | OOD SR | Clean SR | calls | 全额人工步数 | ROHE |","|---:|---|---:|---:|---:|---:|---:|"]
    for k,b in by_budget.items():
        for m,v in b.items():
            lines.append(f"| {k} | {m} | {v['main']['mean']:.2%} | {v['clean']['mean']:.2%} | {v['calls']} | {v['human_steps']} | {decimal(v['rohe'])} |")
    lines+=["",f"排名达标 {rank}，两项 ROHE 达标 {rohe}，两组低偏移达标 {low}。触发双预算停机条件的对照为 {', '.join(stops) or '无'}。",
            "", "| 组 | K | 方法 | 实际 K | OOD | Clean | 首报均值 | 接管成功率 | 拒收计费步数 | 冷启动次数 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,groups in by_group.items():
        for g,methods in groups.items():
            for m,v in methods.items():
                lines.append(f"| {g} | {k} | {m} | {v['k']} | {v['main']:.1%} | {v['clean']:.1%} | {decimal(v['first_alarm'])} | {decimal(v['rescue_success'])} | {v['rejected_steps']} | {v['bill'].get('fallbacks',0)} |")
    lines+=["","| 组 | 方法 | 求助/部署 | 误报/反事实健康 | 人工步数 |","|---|---|---:|---:|---:|"]
    for g,methods in sanity.items():
        for m,v in methods.items():
            lines.append(f"| {g} | {m} | {v['calls']}/{v['deploy']} | {v['false']}/{v['healthy']} | {v['steps']} |")
    write(OUT/"PHASE_B_V42_SEED0_GATE.md","\n".join(lines)+"\n")
    write(OUT/"phase_b_v42_seed0_gate.json",result)
    return result
