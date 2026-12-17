"""Render complete paper panels from the originally registered metrics without changing any estimate."""
from .. import report
_original_md=report.render
_original_tex=report.tex


def rows(d):
    panels=[]
    family=[]
    for k,b in d["by_budget"].items():
        for m,v in b["methods"].items():
            for f,x in v["families"].items():
                for s,c in zip(d["seeds"],x["by_seed"],strict=True):
                    lo,hi=c["wilson95"]
                    t=b["pairwise"].get(m,{}).get(str(s),{}).get("by_family",{}).get(f)
                    family.append([k,s,f,m,c["successes"],c["n"],f"{100*c['sr']:.2f}",f"{100*lo:.2f}--{100*hi:.2f}",report.fmt(t["p_exact"]) if t else "--"])
    panels.append((["K","Seed","Family","Method","Wins","N","SR (%)","Wilson 95% (%)","Paired p"],family))
    costs=[];matched=[];safety=[];tests=[]
    for k,b in d["by_budget"].items():
        for m,v in b["methods"].items():
            costs.append([k,m,v["achieved"],v["cells"],v["calls"],v["human_steps"],v["pv_rejected_steps"],report.fmt(v["rohe"]),report.fmt(v["all_flows"]["rohe"])])
        for m,v in b["attained"].items():
            a,c=v["v42"],v["comparator"]
            matched.append([k,m,v["n"],a["main"]["successes"],c["main"]["successes"],a["main"]["n"],report.fmt(a["rohe"]),report.fmt(c["rohe"])])
    for g,methods in list(d["safety"]["by_group"].items())+[("pooled",d["safety"]["pooled"])]:
        for m,v in methods.items():
            safety.append([g,m,v["calls"],v["n"],v["false_calls"],v["healthy"],v["human_steps"]])
    for g,methods in d["safety"]["paired"].items():
        for m,v in methods.items():
            tests.append([g,m,v["calls"]["n_pairs"],report.fmt(v["calls"]["p_exact"]),report.fmt(v["false_calls_per_deployment"]["p_exact"]),
                          v["h_fpr_jointly_healthy"]["n_pairs"],report.fmt(v["h_fpr_jointly_healthy"]["p_exact"])])
    return [*panels,(["K","Method","Reached","Cells","Calls","Human steps","Rejected steps","OOD ROHE","All-flow ROHE"],costs),
            (["K","Comparator","Matched cells","v4.2 wins","Comparator wins","N","v4.2 ROHE","Comparator ROHE"],matched),
            (["Safety fold","Method","Calls","Deployments","False calls","Healthy","Human steps"],safety),
            (["Safety fold","Comparator","N","Call p","False/deploy p","Joint healthy N","H-FPR p"],tests)]


def render(d):
    text=_original_md(d)
    headings,data=rows(d)[0]
    return text+"\n## 相机与噪声分项的种子区间与配对检验\n\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in [headings,["---"]*len(headings),*data])+"\n"


def tex(d):
    def escape(x):
        return str(x).replace("—","--").replace("_",r"\_").replace("%",r"\%")
    lines=[_original_tex(d)]
    for headers,values in rows(d):
        lines.extend([r"\begin{tabular}{"+str("l"*len(headers))+"}",r"\hline"])
        for r in [headers,*values]:
            lines.append(" & ".join(map(escape,r))+r" \\")
        lines.extend([r"\hline",r"\end{tabular}",""])
    return "\n".join(lines)+"\n"
