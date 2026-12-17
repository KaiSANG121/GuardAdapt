"""GuardAdapt v3 monitor feedback and CPU-only historical holdout replay."""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

GROUPS = ("camera_view311", "camera_view158", "noise40_moka", "camera_view358")
GAMMAS = (("static", 0.), ("aci_0.01", 0.01), ("aci_0.015", 0.015))
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/guard_adapt_v3/overnight_p1_p2a"
MISSING = "历史 eval.jsonl 只保存整局峰值、首次静态报警及终止步数。逐重规划的通道值和风险时间序列未归档。"


def feedback_err(*, alarmed, autonomous_success, human_confirmed_false_alarm=False, rescued=False):
    """Return the verified healthy-episode error bit, or None if unobservable."""
    if rescued and (not alarmed or human_confirmed_false_alarm or autonomous_success):
        raise ValueError("A rescue is an alarmed intervention without an autonomous outcome")
    if human_confirmed_false_alarm and not alarmed:
        raise ValueError("A verified false alarm requires an alarm")
    if alarmed:
        return 1 if human_confirmed_false_alarm else None
    return 0 if autonomous_success else None


def threshold(reference, alpha):
    if not reference:
        raise ValueError("Empty calibration reference")
    if alpha <= 0:
        return math.inf
    if alpha >= 1:
        return -math.inf
    rank = math.ceil((len(reference) + 1) * (1 - alpha))
    return reference[rank - 1] if rank <= len(reference) else math.inf


@dataclass
class OnlineACI:
    """Hold the threshold fixed during the episode, then update on verified feedback."""
    reference: list
    target: float
    gamma: float
    alpha: float = field(init=False)

    def __post_init__(self):
        self.reference = sorted(self.reference)
        if not self.reference or not all(math.isfinite(x) for x in self.reference):
            raise ValueError("Invalid calibration reference")
        if not 0 < self.target < 1 or not math.isfinite(self.gamma) or self.gamma <= 0:
            raise ValueError("Invalid ACI parameters")
        self.alpha = self.target

    def threshold(self):
        return threshold(self.reference, self.alpha)

    def observe(self, **outcome):
        err = feedback_err(**outcome)
        if err is not None:
            self.alpha += self.gamma * (self.target - err)
        return err


def wilson(k, n):
    if n == 0:
        return None
    p = k / n
    z = 1.959963984540054
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0., center - margin), min(1., center + margin)]


def proportion(k, n):
    return {"count": k, "n": n, "value": k / n if n else None, "wilson95": wilson(k, n)}


def mcnemar(before, after):
    if len(before) != len(after):
        raise ValueError("Unpaired vectors")
    lost = sum(bool(a) and not b for a, b in zip(before, after))
    gained = sum(not a and bool(b) for a, b in zip(before, after))
    n = lost + gained
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / (2 ** n))
    return {"n_pairs": len(before), "lost": lost, "gained": gained, "p_exact": p if before else None}


def auroc(failures, healthy):
    if not failures or not healthy:
        return None
    return sum(int(f > h) + 0.5 * (f == h) for f in failures for h in healthy) / (len(failures) * len(healthy))


def midcdf(x, reference):
    return (bisect_left(reference, x) + bisect_right(reference, x)) / (2 * len(reference))


class SmoothCDF:
    """Linear interpolation through distinct midrank knots on the physical [0,1] support."""
    def __init__(self, reference):
        if not reference or list(reference) != sorted(reference) or not all(0 <= x <= 1 for x in reference):
            raise ValueError("Invalid bounded, sorted CDF calibration sample")
        self.x = sorted(set(reference))
        self.y = [midcdf(x, reference) for x in self.x]
        if self.x[0] > 0:
            self.x.insert(0, 0.)
            self.y.insert(0, 0.)
        if self.x[-1] < 1:
            self.x.append(1.)
            self.y.append(1.)

    def __call__(self, x):
        if not 0 <= x <= 1:
            raise ValueError("Monitor channel outside [0,1]")
        i = bisect_left(self.x, x)
        if self.x[i] == x:
            return self.y[i]
        x0, x1 = self.x[i - 1:i + 1]
        y0, y1 = self.y[i - 1:i + 1]
        return y0 + (y1 - y0) * ((x - x0) / (x1 - x0))


def smooth_envelope(config):
    """Bound each smooth peak for an archived midrank peak using the channel supports.

    A joint peak equals the maximum of the two channel peaks. The EMA drawdown
    is continuous in [0,1], while the ratio channel takes exactly 13 values.
    Closed interpolation endpoints widen the interval conservatively.
    """
    dref, sref = config["d_reference"], config["s_reference"]
    d_cdf, s_cdf = SmoothCDF(dref), SmoothCDF(sref)
    points = [(midcdf(x, dref), d_cdf(x), d_cdf(x)) for x in d_cdf.x]
    for a, b in zip(d_cdf.x, d_cdf.x[1:]):
        interior_rank = bisect_right(dref, a) / len(dref)
        points.append((interior_rank, d_cdf(a), d_cdf(b)))
    envelope = {}
    for j in range(13):
        s = j / 12
        sr, sy = midcdf(s, sref), s_cdf(s)
        for dr, dlo, dhi in points:
            rank = max(sr, dr)
            lo, hi = max(sy, dlo), max(sy, dhi)
            if rank in envelope:
                lo = min(lo, envelope[rank][0])
                hi = max(hi, envelope[rank][1])
            envelope[rank] = (lo, hi)
    return envelope


def _auc_bounds(episodes, intervals):
    failed = [b for e, b in zip(episodes, intervals) if not e["success"]]
    healthy = [b for e, b in zip(episodes, intervals) if e["success"]]
    lower = auroc([v[0] for v in failed], [v[1] for v in healthy])
    upper = auroc([v[1] for v in failed], [v[0] for v in healthy])
    return {"value": lower if lower == upper else None, "bounds": [lower, upper] if lower is not None else None}


def _feedback_bounds(episodes, intervals, cfg, gamma):
    # Track attainable alpha states and false alarms. At a given state only the
    # minimum and maximum failure detections matter for the two marginal bounds.
    target = cfg["alpha"]
    states = {(target, 0): (0, 0)}
    for e, (lo, hi) in zip(episodes, intervals):
        next_states = {}
        for (alpha, false), (minimum, maximum) in states.items():
            tau = threshold(cfg["risk_reference"], alpha) if gamma else cfg["threshold"]
            flags = (False, True) if lo <= tau < hi else (lo > tau,)
            for flag in flags:
                a = alpha + gamma * (target - int(flag)) if e["success"] else alpha
                key = (a, false + int(e["success"] and flag))
                delta = int(not e["success"] and flag)
                prev = next_states.get(key)
                low, high = minimum + delta, maximum + delta
                next_states[key] = (min(low, prev[0]), max(high, prev[1])) if prev else (low, high)
        states = next_states
    healthy = sum(e["success"] for e in episodes)

    def rate_bounds(low, high, n):
        return {"value": low / n if low == high and n else None, "count_bounds": [low, high],
                "n": n, "bounds": [low / n, high / n] if n else None,
                "wilson95": wilson(low, n) if low == high else None}

    return {"recall": rate_bounds(min(v[0] for v in states.values()), max(v[1] for v in states.values()),
                                  len(episodes) - healthy),
            "h_fpr": rate_bounds(min(k[1] for k in states), max(k[1] for k in states), healthy)}


def _bounded_metrics(episodes, intervals, cfg):
    return {"auroc": _auc_bounds(episodes, intervals),
            "modes": {name: _feedback_bounds(episodes, intervals, cfg, gamma) for name, gamma in GAMMAS}}


def _point_metrics(episodes, peaks, cfg, timetables=None):
    fail = [p for e, p in zip(episodes, peaks) if not e["success"]]
    healthy = [p for e, p in zip(episodes, peaks) if e["success"]]
    flags_by_mode, modes = {}, {}
    for name, gamma in GAMMAS:
        aci = OnlineACI(cfg["risk_reference"], cfg["alpha"], gamma) if gamma else None
        flags, times = [], []
        for i, (e, peak) in enumerate(zip(episodes, peaks)):
            tau = aci.threshold() if aci else cfg["threshold"]
            flag = peak > tau
            flags.append(flag)
            if flag and not e["success"]:
                if timetables is not None:
                    times.append(next(t for t, score in timetables[i] if score > tau))
                elif tau == cfg["threshold"]:
                    times.append(e["first_alarm"])
                else:
                    times.append(None)
            if aci:
                # A counterfactual alarm in a fully autonomous held-out rollout
                # can be verified retrospectively by the observed, unassisted success.
                aci.observe(alarmed=flag, autonomous_success=e["success"],
                            human_confirmed_false_alarm=flag and e["success"])
        flags_by_mode[name] = flags
        tp = sum(f and not e["success"] for e, f in zip(episodes, flags))
        fp = sum(f and e["success"] for e, f in zip(episodes, flags))
        modes[name] = {"recall": proportion(tp, len(fail)), "h_fpr": proportion(fp, len(healthy)),
                       "median_failure_trigger_step": median(times) if times and None not in times else None,
                       "trigger_steps_known": sum(t is not None for t in times),
                       "alpha_final": aci.alpha if aci else None}
    for name, flags in flags_by_mode.items():
        for success, key in ((False, "failure"), (True, "healthy")):
            ns = [i for i, e in enumerate(episodes) if e["success"] == success]
            modes[name][key + "_mcnemar_vs_static"] = mcnemar([flags_by_mode["static"][i] for i in ns],
                                                             [flags[i] for i in ns])
    return {"auroc": auroc(fail, healthy), "modes": modes, "flags": flags_by_mode}


def _paired_operating_points(a, b, episodes):
    return {name: {key: mcnemar([a["flags"][name][i] for i, e in enumerate(episodes) if e["success"] == success],
                                [b["flags"][name][i] for i, e in enumerate(episodes) if e["success"] == success])
                   for key, success in (("recall", False), ("h_fpr", True))} for name, _ in GAMMAS}


def audit_cell(episodes, cfg):
    """Use per-replan evidence if present. Otherwise give only identifiable values and proven bounds."""
    n = len(episodes)
    if not n:
        raise ValueError("Empty holdout")
    ref = cfg["risk_reference"]
    if cfg["kind"] != "dd_ratio60" or threshold(ref, cfg["alpha"]) != cfg["threshold"]:
        raise ValueError("Unexpected frozen operating point")
    envelope = smooth_envelope(cfg)
    support = sorted(envelope)
    base_score = max(midcdf(0., cfg["d_reference"]), midcdf(0., cfg["s_reference"]))
    tau = cfg["threshold"]
    peaks = [e["risk_peak"] for e in episodes]
    for e, peak in zip(episodes, peaks):
        t = e["first_alarm"]
        if (type(e["success"]) is not bool or not 0 < e["steps"] <= 520 or (not e["success"] and e["steps"] != 520)
                or peak not in envelope or e["replans"] != math.ceil(e["steps"] / 5)
                or bool(e["alarm"]) != (peak > tau) or (t is not None) != e["alarm"]
                or (t is not None and not (0 <= t < e["steps"] and t % 5 == 0))):
            raise ValueError("Inconsistent historical stop/monitor evidence")
    success_t = [e["steps"] for e in episodes if e["success"]]
    failed_t = [e["steps"] for e in episodes if not e["success"]]
    t_cut = median(success_t) if success_t else None
    has_traces = all("monitor_trace" in e for e in episodes)
    tables = smooth_tables = None
    if has_traces:
        dref, sref = cfg["d_reference"], cfg["s_reference"]
        d_cdf, s_cdf = SmoothCDF(dref), SmoothCDF(sref)
        tables, smooth_tables = [], []
        for e in episodes:
            tr = e["monitor_trace"]
            t = tr["t"]
            if list(t) != list(range(0, e["steps"], 5)) or len(t) != len(tr["ema_dd"]) or len(t) != len(tr["ratio60"]):
                raise ValueError("Invalid five-step trace alignment")
            old, new = [], []
            for step, d, s in zip(t, tr["ema_dd"], tr["ratio60"]):
                old.append((step, max(midcdf(d, dref), midcdf(s, sref))))
                new.append((step, max(d_cdf(d), s_cdf(s))))
            if max(x[1] for x in old) != e["risk_peak"] or next((tt for tt, p in old if p > tau), None) != e["first_alarm"]:
                raise ValueError("Raw trace does not reproduce archived risk/first alarm")
            tables.append(old)
            smooth_tables.append(new)

    def measured(time_scores):
        return _point_metrics(episodes, [max(v for _, v in ts) for ts in time_scores], cfg, time_scores)

    old = _point_metrics(episodes, peaks, cfg, tables)
    smooth = {"metrics": measured(smooth_tables), "evidence": "raw_trace"} if has_traces else {
        "identification": _bounded_metrics(episodes, [envelope[p] for p in peaks], cfg),
        "evidence": "channel_rank_bounds", "limitation": MISSING}
    if has_traces:
        smooth["paired_vs_discrete"] = _paired_operating_points(old, smooth["metrics"], episodes)
    elapsed = {"t_cut": t_cut, "time_only_full_auroc": auroc(failed_t, success_t),
               "dd_ratio60_full_auroc": old["auroc"], "windows": {}}

    def sampled_bounds(e, *, cut=None):
        # t=0 is always observed. A full prefix includes the complete risk peak.
        last_step = 5 * (e["replans"] - 1)
        if cut is not None and last_step < cut:
            return (e["risk_peak"],) * 2
        first = e["first_alarm"]
        includes_first = first is not None and (first < cut if cut is not None else first % 10 == 0)
        upper = e["risk_peak"]
        if cut is not None and not includes_first:
            upper = min(upper, support[bisect_right(support, tau) - 1])
        if cut is None and first is not None and first > (last_step // 10) * 10:
            upper = min(upper, support[bisect_right(support, tau) - 1])
        lower = support[bisect_right(support, tau)] if includes_first else base_score
        return lower, upper

    for offset in (0, 50):
        if t_cut is None:
            break
        cut = t_cut + offset
        eligible = [i for i, e in enumerate(episodes) if e["steps"] >= cut]
        record = {"cut": cut, "time_only_capped_auroc": auroc([min(t, cut) for t in failed_t],
                                                               [min(t, cut) for t in success_t]),
                  "at_risk": {"n": len(eligible), "healthy": sum(episodes[i]["success"] for i in eligible)}}
        bounds = [sampled_bounds(e, cut=cut) for e in episodes]
        if has_traces:
            subset = [[point for point in ts if point[0] < cut] for ts in tables]
            metrics = measured(subset)
            record["metrics"] = metrics
            record["paired_vs_full"] = _paired_operating_points(old, metrics, episodes)
            bounds = [(max(p for _, p in ts),) * 2 for ts in subset]
        else:
            record["identification"] = _bounded_metrics(episodes, bounds, cfg)
            record["limitation"] = MISSING
        record["at_risk"]["dd_ratio60_auroc"] = _auc_bounds([episodes[i] for i in eligible],
                                                            [bounds[i] for i in eligible])
        elapsed["windows"]["t_cut" if offset == 0 else "t_cut_plus_50"] = record

    if has_traces:
        ten = measured([[point for point in ts if point[0] % 10 == 0] for ts in tables])
        stride = {"evidence": "raw_trace", "metrics": ten, "paired_vs_five": _paired_operating_points(old, ten, episodes)}
    else:
        bounds = [sampled_bounds(e) for e in episodes]
        stride = {"evidence": "first_crossing_and_peak_bounds", "identification": _bounded_metrics(episodes, bounds, cfg),
                  "median_failure_trigger_step": None, "limitation": MISSING}
    return {"n": n, "success_rate": proportion(len(success_t), n), "trace_count": sum("monitor_trace" in e for e in episodes),
            "discrete_stride5": old, "smooth_cdf": smooth, "elapsed_time": elapsed, "stride10": stride}


def _checked_episodes(path, roster, guard):
    # Admit the entire expected roster, including paired source initializations,
    # before opening any historical data file. Completion order is not ACI order.
    for row in roster:
        guard.check(row)
        guard.assert_open("libero_10/" + row["task"], row["init_index"])
    ids = [f"{r['variant_id']}#init={r['init_index']}" for r in roster]
    if len(set(ids)) != len(ids) or len(ids) != 20:
        raise ValueError(f"Invalid fixed roster for {path}")
    data = path.read_bytes()
    records = [json.loads(line) for line in data.splitlines()]
    by_id = {r["instance_id"]: r for r in records}
    if len(records) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"Missing or unpaired holdout episodes in {path}")
    ordered = [by_id[key] for key in ids]
    for r, expected in zip(ordered, roster):
        if r["instance"] != expected or r["sealed_hits"] != 0:
            raise ValueError(f"Unverified record or seed in {path}")
    return ordered, hashlib.sha256(data).hexdigest()


def _cells(root):
    old = root / "outputs/guard_adapt_diag/cells"
    hist_e = root / "outputs/guard_adapt_diag_e/cells"
    for group in GROUPS:
        base = old / "base" / group if group != GROUPS[-1] else hist_e / group / "Base/k0"
        yield group, "Base/k0", "main", base / "main/eval.jsonl"
        yield group, "Base/k0", "clean", old / "base/clean/eval.jsonl"
        for arm_path in sorted((old / "0B" / group).glob("*")):
            for cohort in ("main", "clean"):
                yield group, arm_path.name + "/k5", cohort, arm_path / cohort / "eval.jsonl"
        for k_path in sorted((hist_e / group).glob("*/k*")):
            arm = k_path.parent.name
            if not k_path.is_dir() or arm == "Base":
                continue
            for cohort in ("main", "clean"):
                yield group, arm + "/" + k_path.name, cohort, k_path / cohort / "eval.jsonl"


def run_part2(progress=None, *, root=ROOT, out=OUT):
    from guard_adapt.v3.inventory_v3 import write
    from guard_adapt.v3.seal_v3 import SealV3

    guard = SealV3.from_disk()
    if guard.sealed_hits:
        raise RuntimeError("Seal audit is not clear")
    plans_file = root / "outputs/guard_adapt_diag_e/schedules_e.json"
    schedule_bytes = plans_file.read_bytes()
    plans = json.loads(schedule_bytes)
    calibrations = root / "outputs/guard_adapt_gate0/gate0a_v2_calibration.json"
    calibration_bytes = calibrations.read_bytes()
    locked = json.loads(calibration_bytes)
    cfg = locked["configs"]["dd_ratio60@0.15"]
    if len(set(locked["calibration_ids"])) != 69:
        raise ValueError("Expected the original 69 calibration identities")
    for k in ("risk_reference", "d_reference", "s_reference"):
        if len(cfg[k]) != 69 or list(cfg[k]) != sorted(cfg[k]):
            raise ValueError(f"Invalid frozen {k}")
    if cfg["second_channel"] != "ratio60":
        raise ValueError("Unexpected stall channel")
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    schedule_hash = hashlib.sha256(schedule_bytes).hexdigest()
    cal_hash = hashlib.sha256(calibration_bytes).hexdigest()
    entries = list(_cells(root))
    expected_keys = {"/".join((g, arm, cohort)) for g, arm, cohort, _ in entries}
    if len(entries) != len(expected_keys):
        raise ValueError("Multiple sources for archived cell")
    dest = out / "part2_monitor_audit.json"
    provenance = {"monitor_module_sha256": code_hash, "schedule_sha256": schedule_hash,
                  "calibration_sha256": cal_hash, "calibration": cfg["name"], "n_calibration": 69}
    previous = json.loads(dest.read_bytes()) if dest.is_file() else {}
    complete = previous.get("cells", {}) if previous.get("provenance") == provenance else {}
    if not set(complete) <= expected_keys:
        raise ValueError("Cell set disagrees with archived schedule")
    result = {"status": "RUNNING", "provenance": provenance, "expected_cells": len(entries),
              "groups": GROUPS, "cells": complete, "gpu_used": False,
              "methods": {
                  "population": "每组冻结 Base 为主分析。另逐一审计正式历史 C、C+、D、E 单元。同一干净对照跨组重复引用，未合并计数。",
                  "smooth": "同一 69 局。两通道的不同校准观测取经验中秩，在物理范围 [0,1] 上分段线性插值。缺少的边界补 (0,0)/(1,1)。所有校准结点分数保持，融合峰值的 69 个校准秩与阈值保持。",
                  "window": "Tcut 为同组同臂同队列成功局终止步数中位数。用 0 ≤ t < min(Tcut,终止步) 的全部现存重规划点另算 Tcut+50；同时报告至少观察至截断点的子集以检查提前终止带来的差别。",
                  "stride": "stride10 只取原有五步通道轨迹中 t%10==0 的点，采用同一冻结阈值，不重估 EMA、不重采样仿真。",
                  "aci": "每个队列按 schedules_e 原序单独初始化 α=0.15。自治无接管留出中，终局成功可事后核验健康位。失败不更新。真实部署仅用显式人类反馈，成功救回不输出错误位。",
                  "bounds": "识别区间是整局峰值和首次报警允许的保守取值范围，非抽样置信区间。离散与连续峰值关系使用两通道秩、ratio60 的 13 个物理值。截断/降频依据 t=0、整局峰值、首次越阈及采样网格。ACI 对所有可能的健康反馈分支递推。相等的上下界才给点估计。",
                  "paired": "精确双侧 McNemar 用同一批失败局或健康局的报警位；95% Wilson 区间仅用于有明确分母的二项比例。AUROC 同分计半。"}}
    for group, arm, cohort, path in entries:
        key = "/".join((group, arm, cohort))
        roster = plans[group][cohort]
        rows, digest = _checked_episodes(path, roster, guard)
        if key in complete and complete[key]["source_sha256"] == digest:
            continue
        cell = audit_cell(rows, cfg)
        cell.update(source=str(path.relative_to(root)), source_sha256=digest,
                    instance_ids=[e["instance_id"] for e in rows], group=group, arm=arm, cohort=cohort)
        complete[key] = cell
        if guard.sealed_hits:
            raise RuntimeError("Seal audit is not clear")
        result["sealed_hits"] = guard.sealed_hits
        write(dest, result)
        if progress:
            progress("part2_cpu_cell", cell=key, completed=len(complete), total=len(entries))
    result["full_trace_cells"] = sum(c["trace_count"] == c["n"] for c in complete.values())
    result["sealed_hits"] = guard.sealed_hits
    if result["sealed_hits"] or set(complete) != expected_keys:
        raise RuntimeError("Incomplete or invalid CPU audit")
    result["status"] = "PASS" if result["full_trace_cells"] == len(entries) else "WARN"
    result["limitation"] = None if result["status"] == "PASS" else MISSING
    write(dest, result)
    if progress:
        progress("part2_complete", result_status=result["status"], cells=len(complete),
              full_trace_cells=result["full_trace_cells"])
    return result
