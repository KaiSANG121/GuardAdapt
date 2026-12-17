"""User-amended Dev adjudication. Preserve original checks and all observed comparisons."""
from unittest.mock import patch
from xml.etree import ElementTree
from . import decision as legacy
from .runtime import OUT, configure, read
from .stream import immutable
from .v41_gate import committed
from .v42_gpu import METHOD_NAMES, GROUPS, SANITY
from .v42_phase_c import NOTE

VERSION="v4.2"
TIMELY="TimelyDAgger-Fair"
MEMBERS=(*legacy.MAIN[:-1],VERSION)
GATE=OUT/"v42_3seed_main_gate.json"
ORIGINAL_DECISION=legacy.decision
ORIGINAL_REPORT=legacy.mds


def cell(method,group,seed,k):
    if method=="Base":
        return legacy.base_cell(group,seed,k)
    return committed(METHOD_NAMES[method],group,seed,k)


def main_gate():
    guard=configure()
    budgets={}
    checks={}
    for k in (5,10):
        methods={m:legacy.combine([cell(m,g,s,k) for g in GROUPS for s in (0,1,2)]) for m in MEMBERS}
        assert all(v["main"]["n"]==240 and v["cells"]==12 for v in methods.values())
        budgets[str(k)]=methods
        checks[str(k)]=all(methods[VERSION]["main"]["successes"]>methods[m]["main"]["successes"] for m in MEMBERS[:-1])
    result=dict(status="PASS" if all(checks.values()) else "NEED_V43",strictly_first=checks,by_budget=budgets,
                n_per_budget=240,sealed_hits=guard.sealed_hits)
    immutable(GATE,result)
    return result


def paired_vectors(group,healthy):
    def lookup(method):
        folder=OUT/"streams"/method/group/"seed-0"
        rows=[read(p) for p in sorted(folder.glob("stream-*.json"))]
        out={(r["instance_id"],r["instance"]["seed"]):r for r in rows}
        assert len(out)==len(rows)==read(folder/"stream.json")["bill"]["n_deploy"]
        return out
    timely,ours=lookup(METHOD_NAMES[TIMELY]),lookup(VERSION)
    pairs=sorted(timely.keys() & ours.keys())
    if healthy:
        pairs=[x for x in pairs if timely[x]["shadow_success"] and ours[x]["shadow_success"]]
    return [(timely[x]["called"],ours[x]["called"]) for x in pairs]


def test_pairs(pairs):
    t=[a for a,b in pairs]
    v=[b for a,b in pairs]
    out=legacy.mcnemar(t,v)
    d=out["lost"]+out["gained"]
    return dict(out,timely_positive=sum(t),v42_positive=sum(v),discordant=d,
                min_attainable_p=min(1.,2.**(1-d)) if pairs else None)


def rohe_summary(rows):
    gains=sum(c["net_ood_episodes"] for c in rows)
    steps=sum(c["bill"]["human_steps"] for c in rows)
    return dict(net=gains,human_steps=steps,calls=sum(c["bill"]["calls"] for c in rows),rohe=gains/steps if steps else None)


def adjudicate(version):
    assert version==VERSION
    r=ORIGINAL_DECISION(version)
    r["original_adjudication"]=dict(checks=dict(r["checks"]),verdict=r["verdict"])
    r["phase_c_amendment"]=read(OUT/"v42_phase_c_v2_protocol.json")
    c1=read(GATE)
    assert c1["status"]=="PASS"
    r["pooled_sanity"]={}
    for field,oldkey in (("call_rate","paired_calls"),("h_fpr","paired_false_calls_jointly_healthy")):
        pooled=[]
        for g in SANITY:
            comp=r["sanity"][g]
            ours,timely=comp[VERSION][field],comp[TIMELY][field]
            r["checks"][f"{g} {field}"]=ours is not None and timely is not None and ours<=.15 and ours<timely
            pairs=paired_vectors(g,field=="h_fpr")
            group_test=test_pairs(pairs)
            assert all(group_test[k]==v for k,v in comp[oldkey].items())
            comp[oldkey]=group_test
            pooled.extend(pairs)
        combined=test_pairs(pooled)
        r["pooled_sanity"][field]=combined
        p=combined["p_exact"]
        r["checks"]["pooled_sanity_"+field]=p is not None and p<.05
    for k,b in r["by_budget"].items():
        kk=int(k)
        assert b["methods"]==c1["by_budget"][k]
        del r["checks"][f"K{k} ROHE vs Timely"]
        r["checks"][f"K{k} net OOD gain strictly beats Timely"]=b["methods"][VERSION]["net_ood_episodes"]>b["methods"][TIMELY]["net_ood_episodes"]
        b["all_deployment_rohe"]={}
        for m in MEMBERS:
            summary=b["methods"][m]
            low=[cell(m,g,0,5) for g in SANITY]
            costs=rohe_summary(low)
            steps=summary["human_steps"]+costs["human_steps"]
            net=summary["net_ood_episodes"]+costs["net"]
            b["all_deployment_rohe"][m]=dict(ood_net=summary["net_ood_episodes"],low_shift_net=costs["net"],
                ood_steps=summary["human_steps"],low_shift_steps=costs["human_steps"],all_steps=steps,net=net,
                rohe=net/steps if steps else None,ood_net_per_all_steps=summary["net_ood_episodes"]/steps if steps else None)
        for m,p in b["attained_comparisons"].items():
            p["v42_rohe"]=rohe_summary([cell(VERSION,g,s,kk) for g,s in p["pairs"]])
            p["comparator_rohe"]=rohe_summary([cell(m,g,s,kk) for g,s in p["pairs"]])
    suites=list(ElementTree.parse(OUT/"v42_invariants.xml").getroot().iter("testsuite"))
    stats={f:sum(int(s.get(f,"0")) for s in suites) for f in ("tests","failures","errors","skipped")}
    r["pytest"]=stats
    r["checks"]["full_pytest_pass"]=stats["tests"]>0 and not any(stats[f] for f in ("failures","errors","skipped"))
    real=read(OUT/"runtime/v42_model_check/b0_invariants.json")
    r["checks"]["hidden15_drift_zero"]=real["pass"] and real["hidden15_drift"]==0.
    r["verdict"]="PASS" if all(r["checks"].values()) else "FAIL"
    return r


def report(metrics):
    def number(val):
        return "—" if val is None else f"{val:.6g}"
    title,body=ORIGINAL_REPORT(metrics).split("\n",1)
    old=metrics["original_adjudication"]
    prior=metrics["phase_c_amendment"]["observed_before_amendment"]
    lines=[title,"",NOTE,"",
           f"本次修订在已查看 {len(prior['cells'])}/12 个主单元以及部分消融后获授权。原终局判据为 {old['verdict']}。",
           "原判据未通过项为 "+", ".join(k for k,v in old["checks"].items() if not v)+"。",
           "修订后保留单组求助率、健康误报率及其方向要求，精确显著性按两组合并的配对样本核验。"
           "给定 d 个不一致对，精确双侧检验最小 p 为 min(1, 2^(1−d))。每组仍分别列出实际 p。"
           "Timely 对照的终局门槛改为配对 OOD 净增成功局数严格领先。两种 ROHE 仍完整报告。","",
           "| 组 | 指标 | 共同配对 | v4.2 阳性 | Timely 阳性 | 不一致对 | 最小可达 p | 实测 p |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for g in (*SANITY,"合并"):
        for f,oldkey in (("call_rate","paired_calls"),("h_fpr","paired_false_calls_jointly_healthy")):
            v=metrics["pooled_sanity"][f] if g=="合并" else metrics["sanity"][g][oldkey]
            lines.append(legacy.row([g,f,v["n_pairs"],v["v42_positive"],v["timely_positive"],v["discordant"],number(v["min_attainable_p"]),number(v["p_exact"])]))
    lines+=["","每个预算的全流成本含 12 条主 Dev 部署流及两个低偏移 Seed-0 流，每条低偏移流只计一次。全流净增数另计低偏移留出局相对 Base 的收益。两个预算共享部分部署成本，分别结算。","",
         "| K | 方法 | OOD 净增 | 低偏移净增 | OOD 人工步 | 低偏移人工步 | OOD ROHE | 全流 ROHE | OOD 净增/全流人工步 |",
         "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k,b in metrics["by_budget"].items():
        for m,v in b["all_deployment_rohe"].items():
            lines.append(legacy.row([k,m,v["ood_net"],v["low_shift_net"],v["ood_steps"],v["low_shift_steps"],number(b["methods"][m]["rohe"]),number(v["rohe"]),number(v["ood_net_per_all_steps"])]))
    lines+=["","| 同达标 K | 对照 | 共同达到预算的组 × 种子 | v4.2 净增/人工步 | 对照净增/人工步 | v4.2 ROHE | 对照 ROHE |","|---:|---|---:|---:|---:|---:|---:|"]
    for k,b in metrics["by_budget"].items():
        for m,p in b["attained_comparisons"].items():
            a,y=p["v42_rohe"],p["comparator_rohe"]
            lines.append(legacy.row([k,m,p["n"],f"{a['net']}/{a['human_steps']}",f"{y['net']}/{y['human_steps']}",number(a["rohe"]),number(y["rohe"])]))
    return "\n".join(lines)+"\n"+body


def main(version=VERSION):
    assert version==VERSION
    with patch.object(legacy,"decision",adjudicate),patch.object(legacy,"mds",report):
        legacy.main(version=version)
