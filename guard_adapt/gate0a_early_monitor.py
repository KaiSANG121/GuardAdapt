"""Gate 0A CPU calibration and sealed-checked evaluation on the two fixed M0 cohorts."""
from __future__ import annotations
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guard_adapt.aci_monitor import apply_components, components, freeze
from guard_adapt.seal import load_seal
from libero_probe.variants import m0_episodes
from p2c.common.probes import Readouts

OUT = ROOT / "outputs/guard_adapt_gate0"
M0 = ROOT / "outputs/libero_m0_m1_probe"
PHASE = ROOT / "outputs/p2c_gate_a/phase0"
PRIMARY = "consecutive-W30-d0.03-r2.5-joint-a0.08"


def read(file):
    return json.loads(file.read_text())


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save_text(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        stream.write(text)
        tmp = Path(stream.name)
    os.replace(tmp, path)


def as_json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def match_schedule(old, split, restored):
    legacy = {r["id"]: r for r in m0_episodes(old, split)}
    current = {r["id"]: r for r in restored}
    if legacy.keys() != current.keys() or len(current) != len(restored):
        raise ValueError(f"Invalid {split} schedule")
    for eid, row in legacy.items():
        for key in ("variant_id", "name", "suite", "perturbation_type", "init_index", "seed", "policy_seed"):
            if row[key] != current[eid][key]:
                raise ValueError(f"M0 and P2C disagree for {eid} on {key}")
    return current


def recovery_onset(path, audit):
    """Offline delay reference from the M0 self-recovery label's own event rules."""
    n = audit["terminal_step"] + 1
    meta = audit["audit_meta"]
    with np.load(path, allow_pickle=False) as a:
        cmds, widths = a["grip_command"][:n], a["gripper_width"][:n]
        grasp = a["grasp"][:n].astype(bool)
        goals = a["predicates"][:n].astype(bool)
    targets = [meta["object_names"].index(k) for k in meta["lift_targets"]]
    closed = False
    closures, releases = [], []
    for i, command in enumerate(cmds):
        if command > .25 and not closed:
            closed = True
            closures.append(i)
        elif command < -.25 and closed:
            closed = False
            releases.append(i)
    onsets = []
    for c in closures:
        end = min(c + 21, next((r for r in releases if r > c), n))
        before = max(0, c - 1)
        minimum = np.min(widths[c:end])
        new_hold = targets and np.any(grasp[c:end, targets] & ~grasp[before, targets])
        if (widths[before] > .035 and minimum < .025) or widths[before] - minimum > .01 or new_hold:
            onsets.append(c)
    if len(onsets) != audit["grasp_attempts"]:
        raise ValueError("Offline grasp timestamp reconstruction differs from M0")
    events = onsets[1:2]
    if len(goals) > 1:
        earned = np.vstack((np.zeros_like(goals[:1]), np.maximum.accumulate(~goals[:-1] & goals[1:])))
        retreats = np.flatnonzero((earned[:-1] & goals[:-1] & ~goals[1:]).any(axis=1)) + 1
        if len(retreats):
            events.append(int(retreats[0]))
    if not events:
        raise ValueError("M0 self-recovery label has no reconstructible event")
    return min(events)


def load_episode(row, split, probe):
    load_seal().check(row)
    eid = row["id"]
    if "/" in eid or not eid.startswith("m0-"):
        raise ValueError("Unsafe episode ID")
    directory = M0 / "m0/data" / split / eid
    episode_meta = read(directory / "episode.json")
    for key in ("id", "variant_id", "init_index", "seed", "policy_seed"):
        if episode_meta[key] != row[key]:
            raise ValueError(f"Unexpected episode metadata: {eid} {key}")
    audit_path = M0 / "m0/audit" / split / (eid + ".json")
    audit = read(audit_path)
    if audit["id"] != eid or type(audit["success"]) is not bool:
        raise ValueError(f"Invalid audit: {eid}")
    term = audit["terminal_step"]
    with np.load(directory / "public.npz", allow_pickle=False) as public:
        t = public["t"]
        keep = t < term
        p = probe.score({"z_minus4_mean": public["z_minus4_mean"][keep]})["p_lin_clamped"]
        state = public["proprio"][keep]
    onset = None
    if split == "test_heldout" and audit["healthy_self_recover"]:
        onset = recovery_onset(audit_path.with_suffix(".npz"), audit)
    return dict(id=eid, t=t[keep], p=p, state=state, success=audit["success"],
                terminal=term, failure_at=audit["t_fail"], recovering=audit["healthy_self_recover"],
                recovery_onset=onset)


def settings_grid():
    yield "baseline", {"kind": "baseline"}
    for kind, w, d, rho in itertools.product(("consecutive", "ratio60"), (25,30,40), (.03,.05), (2.5,3.5)):
        yield f"{kind}-W{w}-d{d}-r{rho}", dict(kind=kind, window=w, d_min=d, rho=rho)


def signals(episodes, settings):
    return [components(e["t"], e["p"], e["state"], settings) for e in episodes]


def calibrated(cal):
    configs = {}
    for key, settings in settings_grid():
        s = signals(cal, settings)
        maxima = [(np.max(d), np.max(k)) for d,k in s]
        rules = [("bonferroni", .10)] if key == "baseline" else itertools.product(("joint","bonferroni"),(.08,.10))
        for rule, alpha in rules:
            name = f"{key}-{rule}-a{alpha}"
            configs[name] = freeze(settings, maxima, alpha, rule)
    assert PRIMARY in configs and len(configs) == 97
    return configs


def median(values):
    return float(np.median(values)) if len(values) else None


def rate(n, total):
    return n / total if total else None


def auroc(labels, risks):
    labels = np.asarray(labels, dtype=bool)
    pos, neg = np.asarray(risks)[labels], np.asarray(risks)[~labels]
    if not len(pos) or not len(neg):
        return None
    differences = pos[:, None] - neg
    return float(np.mean((differences > 0) + .5 * (differences == 0)))


def summarize(episodes, signal, config):
    episode_details = []
    for ep, (d,k) in zip(episodes, signal):
        scored = apply_components(d, k, config)
        triggers = ep["t"][scored["alarm"]]
        at = int(triggers[0]) if len(triggers) else None
        episode_details.append(dict(id=ep["id"], success=ep["success"], self_recover=ep["recovering"],
                                    terminal=ep["terminal"], t_fail=ep["failure_at"], t_star=at,
                                    self_recover_onset=ep["recovery_onset"], peak_risk=scored["peak_risk"]))
    failed = [r for r in episode_details if not r["success"]]
    healthy = [r for r in episode_details if r["success"]]
    recover = [r for r in healthy if r["self_recover"]]
    detected = [r for r in failed if r["t_star"] is not None]
    false = [r for r in healthy if r["t_star"] is not None]
    false_on_recover = [r for r in recover if r["t_star"] is not None]
    result = dict(n=len(episode_details), failed=len(failed), healthy=len(healthy), detected=len(detected),
                  false_stops=len(false), recall=rate(len(detected),len(failed)), h_fpr=rate(len(false),len(healthy)),
                  median_failure_trigger_step=median([r["t_star"] for r in detected]),
                  median_remaining_steps=median([r["terminal"]-r["t_star"] for r in detected]),
                  median_failure_alarm_delay_steps=median([r["t_star"]-r["t_fail"] for r in detected]),
                  n_self_recover=len(recover), n_self_recover_false_stops=len(false_on_recover),
                  healthy_self_recover_h_fpr=rate(len(false_on_recover),len(recover)),
                  healthy_self_recover_median_trigger_step=median([r["t_star"] for r in false_on_recover]),
                  healthy_self_recover_median_alarm_delay_steps=median(
                      [r["t_star"]-r["self_recover_onset"] for r in false_on_recover]),
                  joint_risk_auroc=auroc([not r["success"] for r in episode_details],[r["peak_risk"] for r in episode_details]))
    result["passes"] = (result["recall"] is not None and result["recall"] >= .72 and result["h_fpr"] <= .085
                        and result["median_failure_trigger_step"] is not None and result["median_failure_trigger_step"] <= 260)
    return result, episode_details


def format_report(report):
    def pct(v):
        return "—" if v is None else f"{100*v:.2f}%"
    def num(v):
        return "—" if v is None else f"{v:g}"
    row = report["metrics"]
    doc = [f"# GuardAdapt Gate 0A — {report['status']}", "",
           f"主配置在读取留出轨迹前锁定为 `{PRIMARY}`。校准使用 69 局 M0 dev_cal 成功轨迹，"
           "留出使用完整 155 局。所有实例已通过当前封存规则。", "",
           "| 配置 | 失败检出 | Recall | 健康误停 | H-FPR | 失败中位 t* | 中位剩余步数 | 自愈误停率 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def add(label, met):
        doc.append(f"| {label} | {met['detected']}/{met['failed']} | {pct(met['recall'])} | "
                   f"{met['false_stops']}/{met['healthy']} | {pct(met['h_fpr'])} | "
                   f"{num(met['median_failure_trigger_step'])} | {num(met['median_remaining_steps'])} | "
                   f"{pct(met['healthy_self_recover_h_fpr'])} |")
    add("预先锁定主配置",row)
    add("原始 D∨S 基线",report["baseline"])
    doc += ["", f"主配置自愈成功局误停 {row['n_self_recover_false_stops']}/{row['n_self_recover']}。"
            f"误停局从重置到报警的中位数为 {num(row['healthy_self_recover_median_trigger_step'])} 步，"
            f"相对首次自愈判据事件的中位有符号延迟为 {num(row['healthy_self_recover_median_alarm_delay_steps'])} 步。"
            "事件指第二次有效抓握尝试或已达成子目标首次回退，以两者中较早者为准。"
            "延迟可为负，无误停时无中位数。仅用事后标签时间计算延迟。", "",
            f"基线重新校准得到 τ_D = {report['baseline_check']['tau_d']:.10f}、τ_S = "
            f"{report['baseline_check']['tau_s']:g}。历史逐局首报和成败判定已复核。", "",
            "放行需 Recall ≥ 72%、H-FPR ≤ 8.5%、失败中位 t* ≤ 260 同时满足。"
            "未报警失败局进入召回分母，触发时间与剩余时间的中位数仅使用报警失败局。", "",
            "经验 CDF 与联合风险阈值均按规范在同一组 69 个健康局峰值上计算，"
            "相等取右秩，严格大于阈值才报警。这里报告实测覆盖率。", "",
            f"完整网格包括 96 个耦合候选和 1 个历史基线，其中 "
            f"{len(report['descriptive_passing_candidates'])} 个耦合候选同时达到数值门槛。"
            "下表仅供配置对照，放行判定使用预先锁定的主配置。", "",
            "## 全部留出结果", "",
            "| 配置 | 失败检出 | Recall | 健康误停 | H-FPR | 失败中位 t* | 中位剩余步数 | 自愈误停率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in report["grid"].items():
        add(name,result)
    return "\n".join(doc) + "\n"


def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    original = M0 / "splits.json"
    manifest_path = PHASE / "splits_v2.json"
    manifest = read(manifest_path)
    legacy = read(original)
    old_hash = digest(original)
    if manifest["old_splits_sha256"] != old_hash:
        raise ValueError("Mismatched M0 split digest")
    dev = match_schedule(legacy, "dev_cal", manifest["dev_cal"])
    held = match_schedule(legacy, "test_heldout", manifest["old_test_heldout"])
    # Development-only summary has the frozen healthy roster and no heldout outcomes.
    health_source = PHASE / "healthy_slope_stats.json"
    ids = read(health_source)["episode_ids"]
    assert len(set(ids)) == len(ids) == 69 and len(held) == 155
    calrows = [dev[eid] for eid in sorted(ids)]
    heldrows = [held[eid] for eid in sorted(held)]
    for row in calrows + heldrows:
        load_seal().check(row)
    path = M0 / "m0/P-Linear.npz"
    probe = Readouts(path)
    assert probe.splits_sha256 == old_hash
    cal = [load_episode(r,"dev_cal",probe) for r in calrows]
    assert all(e["success"] for e in cal)
    configs = calibrated(cal)
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in [path, manifest_path, original, health_source,
              Path(__file__), ROOT / "guard_adapt/aci_monitor.py", ROOT / "guard_adapt/seal.py"]}
    lock = dict(primary=PRIMARY, rule="Preselected before heldout; all other configurations are descriptive.",
                inputs=hashes, calibration_ids=sorted(ids), configs=configs)
    lock_path = OUT / "gate0a_freeze.json"
    locked_text = as_json(lock)
    if lock_path.exists() and lock_path.read_text() != locked_text:
        raise RuntimeError("Configuration freeze changed; original lock is preserved")
    if not lock_path.exists():
        save_text(lock_path, locked_text)
    print("Locked primary on 69 healthy episodes; evaluating 155 sealed-checked heldout episodes", flush=True)
    evaluation = [load_episode(r, "test_heldout", probe) for r in heldrows]
    results = {}
    details = {}
    for prefix, setting in settings_grid():
        value = signals(evaluation, setting)
        for name, config in configs.items():
            if not name.startswith(prefix+"-"):
                continue
            metric, trace = summarize(evaluation, value, config)
            results[name] = metric
            if name == PRIMARY or name.startswith("baseline-"):
                details[name] = trace
    assert len(results) == 97
    baseline_name = "baseline-bonferroni-a0.1"
    base = configs[baseline_name]
    historical = read(PHASE / "monitor_thresholds_v2.json")
    assert historical["p_linear_sha256"] == digest(path) and historical["rank"] == 67
    assert abs(base["tau_d"]-historical["tau_D"]) < 1.e-6 and base["tau_k"] == historical["tau_S"]
    historical_held = {r["episode_id"]: r for r in historical["old_test_heldout"]["episodes"]}
    for e in details[baseline_name]:
        ref = historical_held[e["id"]]
        assert (ref["success"],ref["t_first"]) == (e["success"],e["t_star"])
    go = results[PRIMARY]["passes"]
    report = dict(gate="0A", status="GO" if go else "NO-GO", go=go, primary=PRIMARY,
                  n_calibration_successes=len(cal), n_heldout=len(evaluation),
                  split_policy="Clean uses (variant_id, init_index); all other variant IDs excluded in full; every instance_id checked.",
                  monitor_inputs=["frozen P-Linear on z_minus4_mean","public 8D proprio (first three coordinates for distances)"],
                  preterminal="Only contiguous replan timestamps strictly before terminal_step.",
                  calibration="Right-continuous CDF of each channel's healthy episode maxima; same 69 episodes calibrate joint risk maxima; strict >.",
                  delay_reference="t_star (first preterminal trigger) minus first second valid grasp onset or earned predicate regression. Offline scoring only. Median over triggered self-recovery successes.",
                  metrics=results[PRIMARY], frozen_monitor=configs[PRIMARY], freeze_sha256=digest(lock_path),
                  baseline=results[baseline_name], baseline_check=dict(tau_d=base["tau_d"],tau_s=base["tau_k"],rank=67,matched_first_alarms=155),
                  input_sha256=hashes, grid=results, grid_role="descriptive only",
                  descriptive_passing_candidates=[k for k,v in results.items() if k!=baseline_name and v["passes"]],
                  episode_details=details, cpu_wall_seconds=time.monotonic()-start)
    save_text(OUT/"gate0a_report.json",as_json(report))
    save_text(OUT/"gate0a_report.md",format_report(report))
    print(report["status"], PRIMARY, as_json(report["metrics"]), f"descriptive passes {len(report['descriptive_passing_candidates'])}/96")
    return 0 if go else 3


if __name__ == "__main__":
    raise SystemExit(main())
