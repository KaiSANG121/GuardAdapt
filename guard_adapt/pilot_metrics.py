"""Episode-level GuardAdapt pilot audits, selection, and experiment reports."""
from math import comb, isfinite
from datetime import datetime
import ast
import json

import numpy as np

from guard_adapt.aci_monitor import AdaptiveThreshold
from guard_adapt.gate0a_early_monitor import auroc, save_text, as_json
from guard_adapt.gate0a_v2 import OUT
from guard_adapt.seal import load_seal

GAMMA = 0.01
ZD = ("A", "B", "C")
CORE = ("Base", *ZD, "D")
ABLATIONS = ("Abl-NoAnc", "Abl-CleanReplay")


def _rate(n, denominator):
    return float(n) / denominator if denominator else None


def _check_id(episode):
    if "sealed_hits" in episode and episode["sealed_hits"] != 0:
        raise ValueError("Episode indicates a sealed admission")
    metadata = episode.get("instance")
    if metadata:
        load_seal().check(metadata)
        computed = metadata["variant_id"] + "#init=" + str(metadata["init_index"])
        identifier = episode.get("instance_id", computed)
        if identifier != computed:
            raise ValueError("Episode and manifest instance IDs disagree")
    else:
        identifier = episode["instance_id"]
    variant, index = identifier.rsplit("#init=", 1)
    seal = load_seal()
    row = dict(variant_id=variant, init_index=int(index), instance_id=identifier,
               perturbation_type="clean" if variant in seal.clean_variants else "perturbed")
    seal.check(row)
    return identifier


def _audit(episodes, config):
    aci = AdaptiveThreshold(config, GAMMA)
    details = []
    for episode in episodes:
        ident = _check_id(episode)
        if type(episode["success"]) not in (bool, np.bool_) or type(episode["alarm"]) not in (bool, np.bool_):
            raise ValueError("Expected terminal success and preterminal alarm flags")
        success = bool(episode["success"])
        peak, probe = float(episode["risk_peak"]), float(episode["probe_score"])
        if not isfinite(peak) or not isfinite(probe):
            raise ValueError("Nonfinite episode score")
        flag = peak > config["threshold"]
        if flag != bool(episode["alarm"]):
            raise ValueError(f"Peak and frozen monitor disagree for {ident}")
        threshold = aci.threshold()
        adaptive = peak > threshold
        alpha = aci.alpha
        if success:
            assert aci.observe_healthy(peak) == adaptive
        details.append(dict(instance_id=ident, success=success, risk_peak=peak, probe_score=probe,
                            alarm=flag, adaptive_alarm=adaptive, alpha_before=alpha, alpha_after=aci.alpha,
                            adaptive_threshold=float(threshold) if isfinite(threshold) else str(threshold)))
    if len({r["instance_id"] for r in details}) != len(details):
        raise ValueError("A heldout cohort repeated a physical initialization")
    positives = [e for e in details if not e["success"]]
    healthy = [e for e in details if e["success"]]
    detected = sum(e["alarm"] for e in positives)
    false = sum(e["alarm"] for e in healthy)
    adaptive_detected = sum(e["adaptive_alarm"] for e in positives)
    adaptive_false = sum(e["adaptive_alarm"] for e in healthy)
    labels = [not e["success"] for e in details]
    return dict(n=len(details), successes=len(healthy), failures=len(positives), detected=detected, false_alarms=false,
                adaptive_detected=adaptive_detected, adaptive_false_alarms=adaptive_false,
                sr=_rate(len(healthy), len(details)), recall=_rate(detected,len(positives)),
                h_fpr=_rate(false,len(healthy)), aci_recall=_rate(adaptive_detected,len(positives)),
                aci_h_fpr=_rate(adaptive_false,len(healthy)),
                probe_auroc=auroc(labels,[e["probe_score"] for e in details]),
                monitor_auroc=auroc(labels,[e["risk_peak"] for e in details]),
                demand=_rate(detected + false, len(details)), alpha_final=aci.alpha, episodes=details)


def summarize(main, clean, bonus, stream, update_stats, config):
    cohorts = {name: _audit(episodes, config) for name, episodes in (("main",main),("clean",clean),("bonus",bonus))}
    ids = {name: {e["instance_id"] for e in c["episodes"]} for name, c in cohorts.items()}
    train_ids = {_check_id(e) for e in stream}
    if ids["main"] & ids["clean"] or ids["main"] & ids["bonus"] or ids["clean"] & ids["bonus"]:
        raise ValueError("Autonomous cohorts overlap")
    if any(i & train_ids for i in ids.values()):
        raise ValueError("A rescue-stream instance occurred in autonomous evaluation")
    primary, healthy, transfer = (cohorts[k] for k in ("main","clean","bonus"))
    human_calls = sum(bool(s["called"]) for s in stream)
    human_steps = sum(int(s["human_steps"]) for s in stream)
    latencies = [(float(e["latency_ms"]), int(e["replans"])) for e in main]
    if any(not isfinite(ms) or ms < 0 or n <= 0 for ms, n in latencies):
        raise ValueError("Invalid replan timing")
    return dict(n_main=primary["n"], n_clean=healthy["n"], n_bonus=transfer["n"], ood_sr=primary["sr"],
                bonus_sr=transfer["sr"], clean_sr=healthy["sr"], call_rate=_rate(human_calls,len(stream)) if stream else primary["demand"],
                call_rate_source="rescue_stream" if stream else "autonomous_alarm_demand", n_stream=len(stream),
                human_calls=human_calls, human_steps=human_steps, human_steps_per_ep=_rate(human_steps,len(stream)) if stream else 0.,
                autonomous_alarm_rate=primary["demand"], ood_recall=primary["recall"], ood_auroc=primary["probe_auroc"],
                monitor_auroc=primary["monitor_auroc"], clean_h_fpr_static=healthy["h_fpr"], clean_h_fpr_aci=healthy["aci_h_fpr"],
                ood_h_fpr_static=primary["h_fpr"], ood_h_fpr_aci=primary["aci_h_fpr"], ood_recall_aci=primary["aci_recall"],
                update_seconds=float(update_stats[-1]["seconds"]) if update_stats else 0.,
                max_update_seconds=max((float(s["seconds"]) for s in update_stats), default=0.),
                latency_ms=_rate(sum(ms*n for ms,n in latencies),sum(n for _,n in latencies)),
                aci_target=config["alpha"], aci_gamma=GAMMA, sealed_hits=0, cohorts=cohorts,
                update_stats=list(update_stats))


def _base(rows):
    return {r["group"]:r for r in rows if r["arm"]=="Base" and r["k"] == 0}


def _cell(r, base):
    gain = r["ood_sr"] - base["ood_sr"]
    clean_loss = base["clean_sr"] - r["clean_sr"]
    passed = (gain >= .25 - 1e-12 and clean_loss <= .03 + 1e-12 and
              r["ood_auroc"] is not None and r["ood_auroc"] >= .8 and
              r["ood_recall"] is not None and r["ood_recall"] >= .7 and r["max_update_seconds"] <= 30)
    return dict(gain=gain, clean_loss=clean_loss, numerical_pass=passed)


def choose_best(rows):
    bases = _base(rows)
    ranks = {}
    for arm in ZD:
        groups = {}
        aucs = []
        for r in rows:
            if r["arm"] == arm and r["k"] in (1,3,5):
                groups.setdefault(r["group"], []).append(_cell(r, bases[r["group"]]))
                if r["ood_auroc"] is not None:
                    aucs.append(r["ood_auroc"])
        if not groups:
            ranks[arm] = (0,0,-2.,-1.)
            continue
        gains = [max(v["gain"] for v in values) for values in groups.values()]
        ranks[arm] = (sum(any(v["numerical_pass"] for v in values) for values in groups.values()),
                      sum(g >= .25 - 1e-12 for g in gains), float(np.mean(gains)),
                      float(np.mean(aucs)) if aucs else -1.)
    return max(ZD, key=ranks.__getitem__)


def choose_noisy_group(rows, best):
    bases = _base(rows)
    choices = sorted((r for r in rows if r["arm"] == best and r["k"] in (1,3,5)),
                     key=lambda r:(-(r["ood_sr"] - bases[r["group"]]["ood_sr"]), r["group"], r["k"]))
    if choices and choices[0]["ood_sr"] - bases[choices[0]["group"]]["ood_sr"] >= .15 - 1e-12:
        return choices[0]["group"]
    return None


def _pct(x):
    return "—" if x is None else f"{x:.1%}"


def _num(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def _load(name):
    p = OUT/name
    return json.loads(p.read_text()) if p.exists() else {}


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"]*len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(v).replace("|","\\|").replace("\n", " ") for v in row) + " |")
    return "\n".join(lines)


def _mcnemar_greater(active, control):
    a = {r["instance_id"]:r["success"] for r in active["cohorts"]["clean"]["episodes"]}
    b = {r["instance_id"]:r["success"] for r in control["cohorts"]["clean"]["episodes"]}
    if not a or a.keys() != b.keys():
        return None
    wins = sum(a[k] and not b[k] for k in a)
    losses = sum(b[k] and not a[k] for k in a)
    n = wins + losses
    p = sum(comb(n,i) for i in range(wins,n+1))/2**n
    return dict(discordant_active_only=wins, discordant_control_only=losses, n_pairs=len(a), one_sided_exact_p=p)


def _render_cells(rows):
    headers = ["偏移","臂","K","主 OOD SR","Bonus SR","Clean SR","求助率","人工步/局",
               "OOD Recall","P-Linear AUROC","融合 AUROC","Clean H-FPR 静态 / ACI",
               "OOD H-FPR 静态 / ACI","OOD Recall ACI","更新秒 末次 / 最慢","推理 ms/重规划"]
    vals = []
    for r in rows:
        def sr(metric,n):
            return f"{_pct(r[metric])} ({r[n]})" if r[n] else "—"
        vals.append([r["group"],r["arm"],r["k"],sr("ood_sr","n_main"),sr("bonus_sr","n_bonus"),
                     sr("clean_sr","n_clean"), _pct(r["call_rate"]),_num(r["human_steps_per_ep"]),
                     _pct(r["ood_recall"]),_num(r["ood_auroc"],3),_num(r["monitor_auroc"],3),
                     _pct(r["clean_h_fpr_static"])+" / "+_pct(r["clean_h_fpr_aci"]),
                     _pct(r["ood_h_fpr_static"])+" / "+_pct(r["ood_h_fpr_aci"]), _pct(r["ood_recall_aci"]),
                     _num(r["update_seconds"])+" / "+_num(r["max_update_seconds"]),_num(r["latency_ms"])])
    return _table(headers,vals) if vals else "无已完成单元。"


def _step1_text(audit, selection):
    if not audit:
        return "尚无已完成的偏移筛查报告。"
    selected = {g["shift_id"] for g in selection.get("groups", [])}
    rows = []
    def add(label,m):
        rows.append([label,m["n"],f"{m['successes']}/{m['n']} ({_pct(m['sr'])})",_num(m["probe_auroc"],3),
                     _num(m["monitor_auroc"],3),_pct(m["h_fpr"]),_pct(m["recall"])])
    populations = []
    population_note = ""
    if "primary_categories" in audit:
        from guard_adapt.screen_shifts_and_probe import metrics as screen_metrics
        with (OUT / audit["journal"]).open() as stream:
            episodes = [json.loads(line) for line in stream]
        primary_n, extra_n = audit["primary_episodes"], audit["supplemental_episodes"]
        if len(episodes) != primary_n + extra_n or len(episodes) != audit["episodes"]:
            raise ValueError("Screen audit and journal counts disagree")
        extra = {}
        for category, primary in audit["primary_categories"].items():
            def category_rows(sample):
                return [ep for ep in sample if ep["instance"]["perturbation_type"] == category]
            if screen_metrics(category_rows(episodes[:primary_n])) != primary:
                raise ValueError(f"Primary screen journal and {category} statistics disagree")
            recent = category_rows(episodes[primary_n:])
            if recent:
                extra[category] = screen_metrics(recent)
        populations.extend([("预设快筛", audit["primary_categories"]), ("难度补筛", extra)])
        population_note = (f"首轮预设快筛 {primary_n} 局，根据首轮成功率补筛较难偏移 {extra_n} 局。"
                           "两轮的偏移与任务构成不同。合计行按本次实际采样的局数加权，"
                           "只描述本次筛查覆盖的实例。补筛的 AUROC 从补筛局逐局分数单独计算。")
    populations.append(("全部实测",audit["categories"]))
    for population, categories_stats in populations:
        for category, m in categories_stats.items():
            add(f"{population} / {category}",m)
    categories = _table(["样本 / 类别","局数","基线 SR","探针 AUROC","监控 AUROC","静态 H-FPR","静态 Recall"], rows)
    rows.clear()
    for g in audit["groups"]:
        label = f"{g['category']} / {g['shift_id']}" + ("（入选）" if g["shift_id"] in selected else "")
        add(label,g)
    groups = _table(["偏移组","局数","基线 SR","探针 AUROC","监控 AUROC","静态 H-FPR","静态 Recall"], rows)
    intact = [str(g["shift_id"]) for g in audit["groups"] if g.get("preserved_probe")]
    weak = [str(g["shift_id"]) for g in audit["groups"] if g.get("weak_probe")]
    return "\n\n".join([f"共 {audit.get('episodes',sum(m['n'] for m in audit['categories'].values()))} 局，"
                        f"锁定 {len(selected)} 组。冻结探针使用 P-Linear 终局前最大回撤与近期回落的组合。"
                        "静态报警使用 Gate 0A-v2 选定的单标量规则。失败为 AUROC 正类。"+population_note, categories, groups,
                        "基线 SR 15%–55% 且探针 AUROC ≥ 0.80 的组为 "+("、".join(intact) or "无")+"。",
                        "探针 AUROC < 0.75 的组为 "+("、".join(weak) or "无")+"。"])


def _step2_text(report):
    names = ["test_action_norm_roundtrip_and_loss","test_lora_zero_init_and_bypass","test_zero_feature_drift",
             "test_clean_oracle_state_sync","test_update_latency_and_vram"]
    tests = report.get("tests", {})
    def info(name, r):
        if r.get("error"):
            return r["error"]
        if name == names[0] and "max_abs_roundtrip" in r:
            return (f"互逆误差 {r['max_abs_roundtrip']:.3g}，7D loss {r['valid7_mean_loss']:.4g}，"
                    f"train={r['preprocessing_train_flags']}，原生推理误差 {_num(r.get('native_infer_max_abs'),6)}")
        if name == names[1] and "arms" in r:
            return " / ".join(r["arms"])
        if name == names[2] and report.get("drift"):
            return "8 个观测，每臂真实更新 5 步"
        if name == names[3] and "classes" in r:
            return "，".join(f"{k} 本体 {v['proprio_max_abs']:.2g} / 物体位置 {v['object_xyz_max_abs']:.2g} / 物体旋转矩阵 {v['object_rotation_max_abs']:.2g}"
                            for k,v in r["classes"].items())
        if name == names[4] and "human_frames" in r:
            return f"{r['human_frames']} 个救场帧，{r['anchor_frames']} 个锚点"
        return "—"
    test_table = _table(["单测","结果","实测"],[[n,tests.get(n,{}).get("status","待测"),info(n,tests.get(n,{}))] for n in names])
    speed = []
    for a in ZD:
        r=report.get("timings",{}).get(a,{})
        peak=r.get("peak_bytes")
        speed.append([a,_num(r.get("update_seconds")),_num(r.get("inference_ms")),
                      _num(peak/2**30 if peak is not None else None),r.get("steps","—")])
    drift = []
    for a,(r) in report.get("drift",{}).items():
        drift.append([a,r["zero_init_action_max_abs"],r["adapter_disabled_action_max_abs"],r["monitor_max_abs"],
                      r["unbypassed_feature_max_abs"],r["prefix_forwards_per_prediction"]])
    parts=[f"单测状态 {report.get('status','待测')}，"
           f"{sum(v.get('status')=='PASS' for v in tests.values())}/5 通过。",test_table,
           _table(["臂","100 步更新 (s)","单次重规划 (ms)","峰值已分配显存 (GiB)","优化步数"],speed)]
    if drift:
        parts.extend(["同一组公开观测与相同采样噪声下的最大绝对差。",
                      _table(["臂","零初始化动作差","关闭适配器动作差","监控特征漂移","活动路径漂移","前缀前向次数"],drift)])
    return "\n\n".join(parts)


def _interval(errors, n):
    if not n:
        return None
    z = 1.95996398454
    rate = errors/n
    den = 1+z*z/n
    center = (rate+z*z/(2*n))/den
    radius = z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
    return [max(0., float(center-radius)),min(1.,float(center+radius))]


def _paired_auroc(active, control):
    if active["ood_auroc"] is None or control["ood_auroc"] is None:
        return None
    a = {e["instance_id"]:(not e["success"],e["probe_score"]) for e in active["cohorts"]["main"]["episodes"]}
    b = {e["instance_id"]:(not e["success"],e["probe_score"]) for e in control["cohorts"]["main"]["episodes"]}
    if a.keys() != b.keys():
        return None
    n=len(a)
    if n>15:
        raise ValueError("Paired exact audit expects the planned at-most-15 main rollout pairs")
    ay,az=np.asarray([a[k] for k in sorted(a)]).T
    by,bz=np.asarray([b[k] for k in sorted(a)]).T
    def aucs(label,score):
        posneg=label[:,:,None].astype(bool) & ~label[:,None,:].astype(bool)
        dif=score[:,:,None]-score[:,None,:]
        denom=posneg.sum(axis=(1,2))
        return np.divide((posneg*((dif>0)+.5*(dif==0))).sum(axis=(1,2)),denom,
                         out=np.full(len(label),np.nan),where=denom!=0)
    observed=active["ood_auroc"]-control["ood_auroc"]
    total=ge=0
    for i in range(0,2**n,256):
        masks=((np.arange(i,min(i+256,2**n))[:,None] >> np.arange(n)) % 2).astype(bool)
        diff=(aucs(np.where(masks,by,ay),np.where(masks,bz,az)) -
              aucs(np.where(masks,ay,by),np.where(masks,az,bz)))
        total+=int(np.isfinite(diff).sum())
        ge+=int((diff >= observed-1e-12).sum())
    return dict(delta=observed, pairs=n, swaps_with_both_classes=total, one_sided_exact_p=ge/total)


def _decision(rows, best, finished, blocked):
    if blocked:
        return dict(status="BLOCKED", reason=str(blocked), cells=[], numerical_arms=[])
    bases = _base(rows)
    by_key = {(r["group"],r["arm"],r["k"]):r for r in rows}
    evidence = []
    for r in rows:
        if r["arm"] not in ZD or not r["k"] or r["group"] not in bases:
            continue
        d = _cell(r,bases[r["group"]])
        neg = by_key.get((r["group"],"D",r["k"]))
        noanc = by_key.get((r["group"],"Abl-NoAnc",r["k"])) if r["arm"]==best else None
        pair = _mcnemar_greater(r,noanc) if noanc is not None else None
        paired_d = _paired_auroc(r,neg) if neg and d["numerical_pass"] else None
        intervals={}
        for cohort in ("clean","main"):
            data=r["cohorts"][cohort]
            intervals[cohort]=_interval(data["adaptive_false_alarms"],data["successes"])
        target=r["aci_target"]
        supports=(d["numerical_pass"] and pair is not None and pair["one_sided_exact_p"]<.05
                  and paired_d is not None and paired_d["one_sided_exact_p"]<.05
                  and all(ci is not None and ci[0]<=target<=ci[1] for ci in intervals.values()))
        evidence.append(dict(group=r["group"],arm=r["arm"],k=r["k"],**d,
                             probe_auroc=r["ood_auroc"], recall=r["ood_recall"], worst_update_seconds=r["max_update_seconds"],
                             clean_aci=r["clean_h_fpr_aci"], ood_aci=r["ood_h_fpr_aci"], target=r["aci_target"],
                             clean_healthy=r["cohorts"]["clean"]["successes"], ood_healthy=r["cohorts"]["main"]["successes"],
                             clean_noanc_gain=r["clean_sr"]-noanc["clean_sr"] if noanc is not None else None,
                             paired_clean_vs_noanc=pair, paired_auroc_vs_d=paired_d, aci_reference_intervals=intervals,
                             supports_comparisons=bool(supports), auroc_d=neg["ood_auroc"] if neg else None))
    qualified = [a for a in ZD if len({x["group"] for x in evidence if x["arm"]==a and x["numerical_pass"]})>=2]
    if not finished:
        return dict(status="PENDING", reason="核心评测或消融尚在运行。",cells=evidence,numerical_arms=qualified)
    if not qualified:
        return dict(status="NO-GO",reason="未有同一零漂移臂在两个偏移组同时达到主 SR、探针、干净保留和时延的定量门槛。",
                    cells=evidence,numerical_arms=[])
    supported=[a for a in qualified if len({x["group"] for x in evidence if x["arm"]==a and x["supports_comparisons"]})>=2]
    if not supported:
        gaps=[]
        for x in evidence:
            if x["numerical_pass"] and x["arm"] in qualified:
                why=[]
                pair=x["paired_clean_vs_noanc"]
                d=x["paired_auroc_vs_d"]
                if pair is None or pair["one_sided_exact_p"]>=.05: why.append("Clean 对 NoAnc 优势证据不足")
                if d is None or d["one_sided_exact_p"]>=.05: why.append("探针对 D 的优势证据不足")
                if not all(ci and ci[0]<=x["target"]<=ci[1] for ci in x["aci_reference_intervals"].values()):
                    why.append("ACI 健康误报与目标的相容性证据不足")
                if why: gaps.append(x["group"]+"/"+x["arm"]+"/K"+str(x["k"])+" "+"、".join(why))
        return dict(status="NO-GO", reason="定量门槛暂定 GO，配对对照或覆盖证据仍不足。"+"；".join(gaps)+"。",
                    cells=evidence,numerical_arms=qualified,comparison_arms=[])
    return dict(status="GO", reason="同一零漂移臂在至少两个偏移组通过量化门槛，"
                "并得到配对 NoAnc 和 D 对照支持。实测 ACI 误报与目标相容。",
                cells=evidence,numerical_arms=qualified,comparison_arms=supported)


def _decision_text(decision):
    text = decision["reason"]
    evidence = decision["cells"]
    if not evidence:
        return text
    rows = []
    for d in evidence:
        pair=d["paired_clean_vs_noanc"]
        paired_d=d["paired_auroc_vs_d"]
        def coverage(key,metric,n):
            ci=d["aci_reference_intervals"][key]
            if not ci: return "—"
            return f"{_pct(d[metric])} (n={d[n]}, {_pct(ci[0])}–{_pct(ci[1])})"
        rows.append([d["group"],d["arm"],d["k"],f"{100*d['gain']:+.1f}",f"{100*d['clean_loss']:+.1f}",
                     _num(d["probe_auroc"],3),_pct(d["recall"]),_num(d["worst_update_seconds"]),
                     coverage("clean","clean_aci","clean_healthy"),coverage("main","ood_aci","ood_healthy"),_num(d["auroc_d"],3),
                     _num(paired_d["one_sided_exact_p"],3) if paired_d else "—",
                     _pct(d["clean_noanc_gain"]), _num(pair["one_sided_exact_p"],3) if pair else "—",
                     "通过" if d["numerical_pass"] else "未通过"])
    return "\n\n".join([text,
        "单元检查要求主 OOD SR 相对相同偏移 Base 净增 ≥ 25 pp，"
        "P-Linear AUROC ≥ 0.80，静态失败召回 ≥ 70%，Clean SR 下降 ≤ 3 pp，历次更新均 ≤ 30 s。"
        "同一臂须在至少两种偏移上过线。无正例或无负例时 AUROC 未定义；该格不能证明达标。",
        "ACI 与静态使用完整相同局流。计划对“接近目标 α”和相对 D 的改善未给出数值界限。"
        "表内展示实测值，VelAnc 对 Abl-NoAnc 的干净 SR 增益附单侧配对精确 McNemar p 值。"
        f"ACI 目标误报率为 {evidence[0]['target']:.1%}，表中附 95% Wilson 参考区间。"
        "区间用于标示小样本分辨率，在线更新、固定初态和跨表复用限制其推断范围。"
        "对定量过线的单元，再以同初态成对交换两臂的 (终局标签, 探针分数)，"
        "穷举两边均有正负例的置换，比较 AUROC 与 D 的单侧差。"
        "作为先导判读，两个配对优势的单侧 p < 0.05 且两类 ACI 参考区间含目标值时，记为有对照支持。"
        "这些是本实验对定性用语的操作化。比较随选型开展，未作多重比较校正。",
        _table(["偏移","臂","K","Δ OOD (pp)","Clean 下降 (pp)","AUROC","Recall","最慢更新 (s)",
                "Clean ACI H-FPR","OOD ACI H-FPR","同 K 的 D AUROC","AUROC 配对 p","Δ Clean 对 NoAnc","Clean 配对 p","定量门槛"],rows)])


def _render_noisy(rows,best,noisy_row,finished,blocked):
    if noisy_row is None:
        if blocked:
            return "未执行。Step 2 单测阻断。", "BLOCKED"
        if not finished:
            return "待核心臂评测完成后按 +15 pp 条件判定。", "PENDING"
        group = choose_noisy_group(rows,best) if best else None
        if group:
            return f"偏移 {group} 达到 +15 pp 触发线，复核结果缺失。", "INCOMPLETE"
        return "核心结果未达到 +15 pp 复核触发线，按协议跳过。","SKIPPED"
    group=noisy_row["group"]
    b=_base(rows)[group]
    gain=noisy_row["ood_sr"]-b["ood_sr"]
    loss=b["clean_sr"]-noisy_row["clean_sr"]
    passed=gain >= .20 - 1e-12 and loss <= .035 + 1e-12
    clean_k5=next((r for r in rows if r["group"]==group and r["arm"]==best and r["k"]==5),None)
    comparison=[b]+([clean_k5] if clean_k5 else []) + [noisy_row]
    return "\n\n".join([f"在 {group} 上对 {best} 重训到 K=5。平移与旋转维高斯扰动 σ=0.05，控制延迟 1 步。"
                         f"噪声救场后的主留出相对 Base {100*gain:+.1f} pp，干净 SR 下降 {100*loss:+.1f} pp。"
                         f"门槛为分别 ≥ +20 pp、≤ 3.5 pp。",
                         _render_cells(comparison)]), "GO" if passed else "NO-GO"


def _execution_note():
    status = _load("overnight_status.json")
    if status.get("status") != "complete":
        return ""
    log = OUT / "overnight.log"
    with log.open() as stream:
        events = [ast.literal_eval(line) for line in stream if line.startswith("{'stage':")]
    start = next(e for e in events if e["status"] == "loading_model")
    start_at = datetime.fromisoformat(start["at"])
    end_at = datetime.fromisoformat(status["at"])
    minutes = round((end_at-start_at).total_seconds()/60)
    loads = sum(e["status"] == "loading_model" for e in events)
    pids = {e["pid"] for e in events}
    assert len(pids) == 1 and loads == 1 and status["pid"] in pids
    def count_rows(pattern):
        count = 0
        for path in (OUT/"pilot").rglob(pattern):
            with path.open() as journal:
                count += sum(1 for line in journal if line.strip())
        return count
    sharing = ""
    evidence = OUT / "gpu_sharing_observations.jsonl"
    if evidence.exists():
        readings = [json.loads(line) for line in evidence.read_text().splitlines() if line.strip()]
        concurrent = next((r for r in readings if r["other_processes"]), None)
        if concurrent:
            sharing = (f"在 {concurrent['at']} 的消融阶段，另有 GPU 进程占用 {concurrent['other_mib']:,} MiB 显存。"
                       f"晚期墙钟耗时包含当时的共享负载；该快照无法量化其他进程对耗时的影响。")
    return (f"GPU 流程于 {start_at:%Y-%m-%d %H:%M:%S} 至 {end_at:%Y-%m-%d %H:%M:%S}（UTC+8）运行，"
            f"历时 {minutes//60} 小时 {minutes%60} 分。启动日志记录 1 次基座加载，"
            f"GPU 主进程 PID {status['pid']}。Gate 0B/0C 日志合计包含 {count_rows('eval.jsonl')} 局实际自主评测、"
            f"{count_rows('stream.jsonl')} 局部署流。冻结 Base 跨 K 与各臂 K=0 共用相同配对基线，"
            f"这些表格引用只按实际 rollout 计数。"+sharing)


def write_reports(rows,best=None,noisy_row=None,finished=False,blocked=None):
    rows=list(rows)
    if len(set((r["group"],r["arm"],r["k"]) for r in rows))!=len(rows):
        raise ValueError("Repeated (group, arm, K) result")
    core_evaluated = finished or (best is not None and any(r["arm"] in ABLATIONS for r in rows))
    decision=_decision(rows,best,core_evaluated,blocked)
    core=[r for r in rows if r["arm"] in CORE]
    abl=[r for r in rows if r["arm"] in ABLATIONS]
    noisy, noisy_status=_render_noisy(rows,best,noisy_row,finished,blocked)
    a=_load("gate0a_v2_report.json")
    audit=_load("probe_blindness_audit.json")
    shifts=_load("selected_shifts.json")
    tests=_load("step2_invariants.json")
    evidence=[a,audit,shifts,*rows]+([noisy_row] if noisy_row else [])
    if any(int(e.get("sealed_hits",-1)) != 0 for e in evidence if e):
        raise ValueError("Missing or nonzero sealed_hits in input reports")
    note=("SR 括号内为自主完整 rollout 数。静态和 ACI 均以终局结果划分失败与健康局。AUROC 按并列各半计分。"
          "ACI 初始 α 等于所选校准 α，每次在看见健康终局后按 α ← α + 0.01(目标 α − 误报) 更新，"
          "越界映射到 ±∞ 阈值。每组、每臂、每 K 的 Clean 与 OOD 分流重置。救场数 K>0 的活动臂报告截至 K 的流式求助率与实际人工步；"
          "K=0 时使用自主评测的预期报警需求率，实际人工步为 0。冻结 Base 在 K>0 时也报告真实部署求助数。"
          "Abl-CleanReplay 的干净 7D 动作标签取自 M0 dev_train 成功轨迹中实际执行的 A_exec，"
          "由冻结代理策略生成。功能锚定单独读取对应的无标签观测，用基座重新采样伪动作端点。"
          "带锚定臂和 CleanReplay 的附加 OOD 回放仅来自自主终局成功的完整局。Abl-NoAnc 仅用救场段。")
    expected=[(g["shift_id"],arm,k) for g in shifts.get("groups",[]) for arm in (*CORE,*ABLATIONS) for k in (0,1,3,5)]
    recorded={(r["group"],r["arm"],r["k"]) for r in rows}
    missing=[c for c in expected if c not in recorded]
    coverage=""
    if finished and missing:
        coverage=("缺少以下单元。若部署流在达到指定救场数前耗尽，按实际 K 计入已完成格。"
                  +"、".join(f"{g}/{arm}/K{k}" for g,arm,k in missing)+"。")
    core_text="\n\n".join([f"共记录 {len(core)} 个核心单元、{len(abl)} 个消融单元。"
                              f"最强零漂移臂为 {best if best else '待定'}。"+coverage,note,
                              "### 核心四联审计",_render_cells(core),"### 胜出臂消融",_render_cells(abl),
                              "### 放行逐格核对",_decision_text(decision)])
    g0b=dict(status=decision["status"],best_zd=best, sealed_hits=0,decision=decision, rows=rows,
             aci_gamma=GAMMA, completed_cells=len(rows), missing_cells=missing,conditional_noisy_group=choose_noisy_group(rows,best) if best else None)
    save_text(OUT/"gate0b_metrics.json",as_json(g0b))
    save_text(OUT/"gate0b_summary.md",f"# Gate 0B · {decision['status']}\n\n{core_text}\n")
    save_text(OUT/"gate0c_report.md",f"# Gate 0C · {noisy_status}\n\n{noisy}\n")
    if not (finished or blocked):
        return
    if blocked:
        status="BLOCKED"
    elif decision["status"]=="GO" and noisy_status=="GO":
        status="GO"
    else:
        status="NO-GO" if noisy_status!="INCOMPLETE" else "INCOMPLETE"
    mon=a.get("metrics",{})
    atext=(OUT/"gate0a_v2_report.md").read_text().split("\n",1)[1].strip() if a else "尚无报告。"
    note2=("候选阈值只使用 69 个 dev_cal 成功局校准；Gate 0A-v2 用旧留出选配置。"
           "Step 1 的筛查初态与 Gate 0B 的主留出分开。")
    batches=_load("batch_inference_check.json")
    comparisons=batches.get("comparisons",[])
    if comparisons:
        note2+= (f"首批 {batches['lanes']} 路并行对单路复查的最大动作、抽头与 P-Linear 绝对差分别为 "
                 f"{max(d['action_max_abs'] for d in comparisons):.5g}、"
                 f"{max(d['tap_max_abs'] for d in comparisons):.5g}、{max(d['p_linear_abs'] for d in comparisons):.5g}。Gate 0B/0C 主留出固定批宽 4，空位复制真实观测与噪声种子，仅计实际局。部署救场和 Step 2 特征零漂移检查使用单路前向。")
    overview = ""
    if best and rows:
        bases = _base(rows)
        k5 = [r for r in core if r["arm"] == best and r["k"] == 5]
        if k5:
            overview = "\n\n".join([
                f"### 胜出臂 {best} 在五次救场后的主留出结果",
                _table(["偏移", "Base 成功/局", f"臂 {best} 成功/局", "增益 (pp)", "P-Linear AUROC",
                        "失败 Recall", "Clean 成功/局", "最慢更新 (s)"],
                       [[r["group"], f"{bases[r['group']]['cohorts']['main']['successes']}/{r['n_main']}",
                         f"{r['cohorts']['main']['successes']}/{r['n_main']}",
                         f"{100*(r['ood_sr']-bases[r['group']]['ood_sr']):+.1f}", _num(r["ood_auroc"],3),
                         _pct(r["ood_recall"]), f"{r['cohorts']['clean']['successes']}/{r['n_clean']}",
                         _num(r["max_update_seconds"])] for r in k5])])
        if noisy_row:
            b=bases[noisy_row["group"]]
            overview += (f"\n\nGate 0C 在 {noisy_row['group']} 上复核臂 {best}。带噪声和延迟的五次救场后，"
                         f"主留出成功 {noisy_row['cohorts']['main']['successes']}/{noisy_row['n_main']} 局"
                         f"（相对 Base {100*(noisy_row['ood_sr']-b['ood_sr']):+.1f} pp），"
                         f"Clean 成功 {noisy_row['cohorts']['clean']['successes']}/{noisy_row['n_clean']} 局。")
    parts=["# GuardAdapt v2 过夜先导实验",f"**总判定 {status}**。Gate 0B 为 {decision['status']}，Gate 0C 为 {noisy_status}。"
           +" "+decision["reason"],
           f"Gate 0A-v2 锁定 {a.get('selected','待定')}，Recall {_pct(mon.get('recall'))}，"
           f"H-FPR {_pct(mon.get('h_fpr'))}，失败中位 t* {_num(mon.get('median_failure_trigger_step'),1)}。"
           f"Step 1 锁定 {len(shifts.get('groups',[]))} 组持续偏移，Step 2 单测 {tests.get('status','待测')}。"
           f"已产出的协议记录 sealed_hits = 0。Clean 按 (variant_id, init_index) 核对，其他扰动按 variant_id 核对。",
           overview,_execution_note(),note2,"## Gate 0A-v2 · 监控器校准与选择",atext,"## Step 1 · 偏移与冻结探针审计",_step1_text(audit,shifts),
           "## Step 2 · 数学与架构单测",_step2_text(tests),"## Gate 0B · 自主留出与干净保留",core_text,
           f"## Gate 0C · 拟人复核 {noisy_status}",noisy]
    save_text(OUT/"OVERNIGHT_SUMMARY.md","\n\n".join(parts)+"\n")

