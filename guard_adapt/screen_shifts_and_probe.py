"""Uninterrupted GuardAdapt rollouts, per-episode durable screening and shift lock."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from guard_adapt.env_loader import OUT, PROBE, ROOT, VisualEnv, catalog, make_instance
from guard_adapt.gate0a_v2 import FrozenMonitor
from guard_adapt.seal import load_seal
from p2c.common.probes import Readouts

PROBE_FILE = ROOT / "outputs/libero_m0_m1_probe/m0/P-Linear.npz"
SHARED = {"background": ("table_1","table_12","table_3","tb_20"),
          "light": ("light_15","light_11","light_2","light_38"),
          "noise": ("noise_1","noise_4","noise_5","noise_8")}
HORIZON = 520
VERSION = "m0_5step_terminal_20261122_v2"


def stable_seed(*fields):
    packet = json.dumps(fields, separators=(",",":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(packet).digest()[:4], "big")


@lru_cache(maxsize=1)
def _probe():
    return Readouts(PROBE_FILE)


def probe_progress(tap):
    return _probe().score({"z_minus4_mean": tap})["p_lin_clamped"]


def episode_probe_score(progress):
    p = np.asarray(progress, dtype=np.float64)
    # Same failure score and preterminal support as the historical M0 evaluator.
    recent = np.zeros_like(p)
    recent[3:] = np.maximum(0.0, p[:-3] - p[3:])
    return float(np.max(np.maximum.accumulate(p) - p + recent))


def _atomic(name, obj):
    path = OUT / name
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    with staged.open("w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    staged.replace(path)


def _append(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class _Episode:
    def __init__(self, model, row):
        self.model = model
        self.row = row
        self.env = VisualEnv(row)
        self.monitor = FrozenMonitor()
        self.t = 0
        self.progress = []
        self.risks = []
        self.ms = []

    def __enter__(self):
        self.env.__enter__()
        try:
            self.obs = self.env.reset()
        except BaseException:
            self.env.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        self.env.__exit__(*exc)

    def seed(self):
        return stable_seed("policy", self.row["seed"], self.t)

    def advance(self, args):
        prediction, latency = args
        actions, tap = prediction
        p = probe_progress(tap)
        static = self.monitor.update(self.t, p, self.obs["observation/state"])
        self.progress.append(p)
        self.risks.append(float(static["score"]))
        self.ms.append(float(latency))
        self.obs, success, n = self.env.step_chunk(actions[:5])
        self.t += n
        if not success and self.t < HORIZON:
            return None
        return dict(instance=self.row, success=success, steps=self.t, replans=len(self.progress),
                    risk_peak=max(self.risks), alarm=self.monitor.first_alarm is not None,
                    first_alarm=self.monitor.first_alarm, probe_score=episode_probe_score(self.progress),
                    latency_ms=float(np.mean(self.ms)), sealed_hits=0)


def autonomous_many(model, rows, on_episode=None, *, batch_size=None):
    """Yield completed episodes to on_episode(record); return results in row order.

    Every lane stops only on simulator-confirmed success or 520 env steps. The
    combined policy wall time per replan is reported separately from throughput.
    """
    rows = list(rows)
    if not rows:
        return []
    batch_size = batch_size or int(os.environ.get("GUARD_ADAPT_ROLLOUT_BATCH","4"))
    if batch_size < 1:
        raise ValueError("Expected positive rollout batch size")
    if not hasattr(model, "predict_many"):
        batch_size = 1
    results = [None] * len(rows)
    next_id = 0
    # Each lane has an independent isolated simulator. Closing as soon as an
    # episode finishes permits immediate durable commit and replacement.
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=batch_size))
        active = {}
        while active or next_id < len(rows):
            while len(active) < batch_size and next_id < len(rows):
                ep = _Episode(model, rows[next_id])
                handle = ExitStack()
                stack.callback(handle.close)
                handle.enter_context(ep)
                active[next_id] = (ep, handle)
                next_id += 1
            indices = list(active)
            eps = [active[i][0] for i in indices]
            start = time.perf_counter()
            if len(eps) == 1:
                predictions = [model.predict(eps[0].obs, seed=eps[0].seed())]
            else:
                predictions = model.predict_many([e.obs for e in eps], [e.seed() for e in eps])
            elapsed_ms = (time.perf_counter()-start)*1000.
            if len(eps) > 1 and not (OUT / "batch_inference_check.json").is_file():
                deltas = []
                for ep, (actions, feature) in zip(eps, predictions, strict=True):
                    a1, f1 = model.predict(ep.obs, seed=ep.seed())
                    deltas.append(dict(instance=ep.row, step=ep.t,
                        action_max_abs=float(np.max(np.abs(actions-a1))),
                        tap_max_abs=float(np.max(np.abs(feature-f1))),
                        p_linear_abs=abs(probe_progress(feature)-probe_progress(f1))))
                _atomic("batch_inference_check.json",dict(lanes=len(eps),comparisons=deltas,
                    definition="Physical actions, raw fp32 pooled features and clamped P-Linear versus singleton with identical public observation and noise seed."))
            if len(eps) != len(predictions):
                raise ValueError("Wrong policy batch length")
            futures = [pool.submit(e.advance, (pred, elapsed_ms)) for e, pred in zip(eps, predictions)]
            for i, fut in zip(indices, futures):
                rec = fut.result()
                if rec is None:
                    continue
                active.pop(i)[1].close()
                results[i] = rec
                if on_episode is not None:
                    on_episode(rec)
    return results


def autonomous(model, row):
    return autonomous_many(model, [row], batch_size=1)[0]


def _auroc(healthy, failures):
    if not healthy or not failures:
        return None
    f = np.array(failures)[:,None]
    h = np.array(healthy)[None,:]
    return float(np.mean((f>h) + .5*(f==h)))


def metrics(rows):
    healthy = [r for r in rows if r["success"]]
    failures = [r for r in rows if not r["success"]]
    def auc(field):
        return _auroc([r[field] for r in healthy], [r[field] for r in failures])
    false = sum(r["alarm"] for r in healthy)
    detected = sum(r["alarm"] for r in failures)
    return dict(n=len(rows), successes=len(healthy), failures=len(failures), sr=len(healthy)/len(rows),
                probe_auroc=auc("probe_score"), monitor_auroc=auc("risk_peak"),
                false_alarms=false, detected_failures=detected,
                h_fpr=false/len(healthy) if healthy else None, recall=detected/len(failures) if failures else None)


def _group(category, shift_id, entries):
    return dict(category=category, shift_id=shift_id, entries=sorted(entries,key=lambda r:r["name"]))


def _inventory():
    rows = catalog()
    by_shift = defaultdict(list)
    for row in rows:
        if row["perturbation_type"] != "clean":
            by_shift[(row["perturbation_type"],row["shift_id"])].append(row)
    primary, extra = [], defaultdict(list)
    for kind, ids in SHARED.items():
        for shift in ids:
            primary.append(_group(kind,shift,by_shift[kind,shift]))
        # Every item in a hard follow-up meets the published difficulty cut.
        # Rank by maximum task coverage, then difficulty and a fixed seed.
        for (typ, shift), group in by_shift.items():
            if typ != kind or shift in ids:
                continue
            hard = [r for r in group if r["difficulty_level"] >= 4]
            if len(hard) >= 6:
                extra[kind].append(_group(kind,shift,hard))
            elif kind in ("light","background") and len(hard) >= 4 and len(group) >= 6:
                extra[kind].append(dict(_group(kind,shift,hard),
                    bonus_entries=[r for r in group if r["difficulty_level"] < 4]))
        extra[kind].sort(key=lambda g:(-len(g["entries"]),-np.mean([r["difficulty_level"] for r in g["entries"]]),
                                       stable_seed("supplement",g["shift_id"])))
    # The published IDs encode five different noise mechanisms. Within the
    # harder pool cover zoom and fog, then bracket heavy Gaussian blur (19)
    # using lower severities of that same corruption before testing glass.
    noise_order = ["noise_19","noise_30","noise_29","noise_39","noise_17","noise_18","noise_15"]
    extra["noise"].sort(key=lambda g:noise_order.index(g["shift_id"]) if g["shift_id"] in noise_order else len(noise_order))
    cameras = [r for r in rows if r["perturbation_type"] == "camera"]
    picked = []
    for difficulty in (3,4,5):
        choices = [r for r in cameras if r["base_task"] not in [a["base_task"] for a in picked]]
        r = min(choices,key=lambda x:(abs(x["difficulty_level"]-difficulty), stable_seed("camera",x["name"])))
        picked.append(r)
        primary.append(_group("camera",r["shift_id"],[r]))
    used = {r["variant_id"] for r in picked}
    rest = sorted((r for r in cameras if r["variant_id"] not in used and r["difficulty_level"]>=4),
                  key=lambda r:(-r["difficulty_level"],stable_seed("extra camera",r["name"])))
    extra["camera"] = [_group("camera",r["shift_id"],[r]) for r in rest]
    return primary,extra


def _instances(group):
    out = []
    for r in group["entries"]:
        indices = group.get("screen_init_indices", range(4)) if group["category"]=="camera" else [stable_seed("init",r["base_task"])%4]
        for i in indices:
            out.append(make_instance(r,i,stable_seed("screen",r["variant_id"],i)))
    return out


def _prioritize_camera(groups, saved):
    """Use only nonsealed development evidence to choose more camera BDDLs.

    The prior episode is never counted in the screen. Score each prioritized
    variant on four different initial states, freezing the schedule on first use.
    """
    from libero_probe.variants import m0_episodes
    path = OUT / "supplemental_camera_order.json"
    pending = {g["shift_id"]:g for g in groups}
    if path.exists():
        plan = json.loads(path.read_text())
    else:
        m0 = ROOT/"outputs/libero_m0_m1_probe"
        index = {g["entries"][0]["variant_id"]:gid for gid,g in pending.items()}
        seal = load_seal()
        # Keep the identity and init schedule of every started fresh rollout.
        started = []
        for v in saved.values():
            gid = v["instance"]["shift_id"]
            if gid in pending and gid not in started:
                started.append(gid)
        previous = {}
        development = json.loads((m0/"splits.json").read_text())
        for r in m0_episodes(development,"dev_train"):
            gid = index.get(r["variant_id"])
            if gid is None or gid in started:
                continue
            if ("libero_10/"+r["base_task"],r["init_index"]) in seal.sealed_clean_pairs:
                continue
            seal.check(r)
            label = json.loads((m0/"m0/audit/dev_train"/(r["id"]+".json")).read_text())
            if label["success"] is False:
                previous[gid] = dict(episode_id=r["id"], variant_id=r["variant_id"], init_index=r["init_index"])
        priority = [gid for gid in pending if gid in previous]
        rest = [gid for gid in pending if gid not in previous and gid not in started]
        plan = dict(ordered=started+priority+rest,dev_train_failure=previous,
                    reason="Fewer than three qualifying groups after four fresh camera screens; prioritize independent development failures on new inits.",
                    sealed_hits=0)
        _atomic(path.name,plan)
    rank = {gid:i for i,gid in enumerate(plan["ordered"])}
    groups.sort(key=lambda g:rank[g["shift_id"]])
    for g in groups:
        prior = plan["dev_train_failure"].get(g["shift_id"])
        if prior:
            g["prior_dev_train_failure"] = prior
            g["screen_init_indices"] = [j for j in range(5) if j != prior["init_index"]][:4]


def _key(row):
    return row["variant_id"], row["init_index"]


def _load_journal(path, protocol):
    rows = {}
    if not path.exists():
        return rows
    with path.open("r+b") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(start)
                f.flush()
                os.fsync(f.fileno())
                break
            rec = json.loads(line)
            if rec["protocol"] != protocol or rec["sealed_hits"] != 0:
                raise ValueError("Step 1 checkpoint protocol mismatch")
            row = rec["instance"]
            make_instance(row,row["init_index"],row["seed"])
            key = _key(row)
            if key in rows:
                raise ValueError("Duplicate Step 1 journal episode")
            rows[key] = rec
    return rows


def add_primary_audit(audit):
    """Separate the prespecified 120-episode estimate from harder adaptive sampling."""
    primary,_ = _inventory()
    fixed = {_key(r) for g in primary for r in _instances(g)}
    records = [json.loads(line) for line in (OUT/"step1_episodes.jsonl").read_text().splitlines()]
    sample = [rec for rec in records if _key(rec["instance"]) in fixed]
    if len(sample) != len(fixed) or len(sample) != 120:
        raise ValueError("Incomplete prespecified screening cohort")
    audit.update(primary_episodes=len(sample),supplemental_episodes=len(records)-len(sample),
                 primary_categories={k:metrics([r for r in sample if r["instance"]["perturbation_type"] == k])
                     for k in ("background","light","noise","camera")},
                 category_population="categories includes every measured episode; primary_categories contains only the 120 predeclared screens before difficulty-based follow-up.")
    return audit


def run_screen(model):
    primary, extra = _inventory()
    protocol = dict(version=VERSION, splits=load_seal().manifest_sha256,
                    probe_sha256=hashlib.sha256(PROBE_FILE.read_bytes()).hexdigest(),
                    monitor_sha256=hashlib.sha256((OUT/"gate0a_v2_report.json").read_bytes()).hexdigest())
    journal = OUT/"step1_episodes.jsonl"
    saved = _load_journal(journal,protocol)
    evaluated = []
    def run(groups):
        if not groups:
            return
        instances = [r for g in groups for r in _instances(g)]
        needed = [r for r in instances if _key(r) not in saved]
        def commit(rec):
            key = _key(rec["instance"])
            if key in saved:
                raise ValueError("Screen attempted to recommit an episode")
            rec["protocol"] = protocol
            _append(journal,rec)
            saved[key] = rec
            print("Step 1",len(saved),rec["instance"]["shift_id"],"success",rec["success"],flush=True)
        autonomous_many(model,needed,commit)
        for g in groups:
            rows = [saved[_key(r)] for r in _instances(g)]
            m = metrics(rows)
            evaluated.append(dict(g,metrics=m,
                screen_instances=[dict(variant_id=r["instance"]["variant_id"],init_index=r["instance"]["init_index"]) for r in rows]))
    run(primary)
    def eligible(g):
        return .15 <= g["metrics"]["sr"] <= .55
    for kind, choices in extra.items():
        groups = [g for g in evaluated if g["category"]==kind]
        pooled_sr = sum(g["metrics"]["successes"] for g in groups) / sum(g["metrics"]["n"] for g in groups)
        if choices and pooled_sr > .8 and not any(eligible(g) for g in groups):
            run([choices.pop(0)])
    # Continue searching if three empirically eligible groups have not emerged.
    for g in evaluated:
        g["supplemental"] = not any(g["shift_id"] == p["shift_id"] for p in primary)
    # A resumed adaptive screen must count every previously started group in
    # its original definition, independent of ordering of future candidates.
    planned = OUT/"supplemental_camera_order.json"
    prior = json.loads(planned.read_text())["dev_train_failure"] if planned.exists() else {}
    started = list(dict.fromkeys(rec["instance"]["shift_id"] for rec in saved.values()))
    for gid in started:
        if any(g["shift_id"] == gid for g in evaluated):
            continue
        matches = [(kind,g) for kind,groups in extra.items() for g in groups if g["shift_id"]==gid]
        if len(matches) != 1:
            raise ValueError(f"Prior rollout has ambiguous or unknown shift {gid}")
        kind,g = matches[0]
        if gid in prior:
            g["prior_dev_train_failure"] = prior[gid]
            g["screen_init_indices"] = [j for j in range(5) if j != prior[gid]["init_index"]][:4]
        extra[kind].remove(g)
        run([g])
        evaluated[-1]["supplemental"] = True

    prioritized = False
    while True:
        accepted = [g for g in evaluated if eligible(g)]
        if (not prioritized and extra["camera"] and len(accepted)<3
                and sum(g["category"]=="camera" for g in evaluated)>=4):
            _prioritize_camera(extra["camera"],saved)
            prioritized = True
        kinds = {g["category"] for g in accepted}
        choices = [k for k in ("camera","light","background","noise") if extra[k]]
        if len(accepted) >= 3:
            if len(kinds) >= 3 and "camera" in kinds:
                break
            # With three qualifying groups already measured, screen one harder ID
            # for each missing priority family before choosing duplicate families.
            choices = [k for k in choices if k not in kinds and (len(kinds)<3 or k=="camera")
                       and not any(g.get("supplemental") and g["category"]==k for g in evaluated)]
        if not choices:
            break
        scores = {g["shift_id"]:g["metrics"]["sr"] for g in evaluated}
        bracket = next((g for g in extra["noise"] if g["shift_id"]=="noise_16"), None)
        if (len(accepted)<3 and bracket and scores.get("noise_15",0)>.55 and scores.get("noise_17",1)<.15):
            extra["noise"].remove(bracket)
            run([bracket])
        else:
            kind = min(choices,key=lambda k:(sum(eligible(g) for g in evaluated if g["category"]==k),
                                             sum(g["category"]==k for g in evaluated)))
            run([extra[kind].pop(0)])
        evaluated[-1]["supplemental"] = True
    qualified = [g for g in evaluated if eligible(g)]
    chosen = []
    while qualified and len(chosen)<3:
        kinds = {g["category"] for g in chosen}
        winner = min(qualified,key=lambda g:(g["category"] in kinds,
                    len(chosen)==0 and g["category"]!="camera",g["metrics"]["sr"],
                    -g["metrics"]["n"],g["shift_id"]))
        chosen.append(winner)
        qualified.remove(winner)
    all_records = [saved[_key(r)] for g in evaluated for r in _instances(g)]
    if len(saved)!=len(all_records) or len({_key(r["instance"]) for r in all_records})!=len(all_records):
        raise ValueError("Unexpected Step 1 screen journal population")
    by_category = {k:metrics([r for r in all_records if r["instance"]["perturbation_type"]==k])
                   for k in ("background","light","noise","camera")}
    audits = []
    for g in evaluated:
        m=g["metrics"]
        a=m["probe_auroc"]
        audits.append(dict(category=g["category"],shift_id=g["shift_id"],**m,
                           eligible_sr=eligible(g),preserved_probe=eligible(g) and a is not None and a>=.8,
                           weak_probe=a is not None and a<.75))
    audit = dict(protocol=protocol,categories=by_category,groups=audits,sealed_hits=0,episodes=len(all_records),
                 score_definition="M0 max over actionable ticks of cumulative drawdown plus positive 15-step recent drop, failure-positive, ties half-credit; H-FPR and Recall use frozen Gate 0A-v2.",
                 null_metric="No healthy or no failed episode in denominator",
                 journal=journal.name,screen_init_indices=sorted({r["instance"]["init_index"] for r in all_records}))
    _atomic("probe_blindness_audit.json",add_primary_audit(audit))
    selection = dict(protocol=protocol,groups=chosen,screen_instances=[dict(variant_id=r["instance"]["variant_id"],
                     init_index=r["instance"]["init_index"]) for r in all_records],sealed_hits=0,
                     criteria="SR in [0.15,0.55]. Prefer camera, then category diversity, lower SR, more episodes.",
                     complete=len(chosen)==3)
    _atomic("selected_shifts.json",selection)
    return selection
