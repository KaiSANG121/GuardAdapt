"""Paired diagnostic matrix, conditional noise selection, and online rescue updates."""
import json
from guard_adapt.clean_pools import sample_provenance
from guard_adapt.diag_rollout import deploy, install_sim_runtime
from guard_adapt.diag_schedule import schedules, OLD, OUT
from guard_adapt.gate0a_v2 import FrozenMonitor
from guard_adapt.gate0b_online_lora_pilot import evaluations, load_stream
from guard_adapt.pilot_data import append, dump, ident, json_file, lines, read, seed
from guard_adapt.seal import load_seal

WORK = OUT / "cells"


def put_once(path, obj):
    if path.is_file():
        assert json.loads(path.read_text()) == obj, str(path)
    else:
        json_file(path, obj)


def evaluate(model, folder, roster):
    episodes = evaluations(model, folder, roster)
    assert len(episodes) == len(roster) == 20
    assert all(r["instance"] == instance and r["sealed_hits"] == 0
               for r, instance in zip(episodes, roster, strict=True))
    return episodes


def train(model, group, arm, folder, fold, anchors, noisy, state):
    model.set_arm(arm, seed=seed("diag-init", arm, group))
    folder.mkdir(parents=True, exist_ok=True)
    stream, human, success, updates = load_stream(folder)
    assert [ident(r) for r in fold["stream"][:len(stream)]] == [r["instance_id"] for r in stream]
    assert all(r["effective_update"] == (r["update"] is not None) for r in stream)
    k = len(updates)
    if k:
        model.import_adapters(read(folder / f"adapter-{k}.pkl"))
    for idx in range(len(stream), len(fold["stream"])):
        if k == 5:
            break
        r, h, s = deploy(model, fold["stream"][idx], noisy=noisy)
        assert r["sealed_hits"] == 0 and r["human_samples"] == len(h)
        assert not h or r["effective_update"]
        assert r["raw_human_samples"] == r["human_steps"] <= 120
        r.update(data=None, update=None)
        if h or s:
            r["data"] = f"samples-{idx}.pkl.gz"
            dump(folder / r["data"], (h, s), True)
        human.extend(h)
        success.extend(s)
        if r["effective_update"]:
            assert h and r["first_alarm"] <= 520 - 25
            k += 1
            stats = model.update(human, anchors=anchors, success_replay=success,
                                 steps=40, seed=seed("diag-update", group, arm, k))
            r["update"] = stats
            updates.append(stats)
            dump(folder / f"adapter-{k}.pkl", model.export_adapters())
        append(folder / "stream.jsonl", r)
        stream.append(r)
        state("stream", group=group, arm=arm, gate="0C" if noisy else "0B", episode=idx+1,
              k=k, human_samples=len(h), update_seconds=r["update"]["seconds"] if r["update"] else None)
    if k != 5:
        raise RuntimeError(f"{group}/{arm} exhausted {len(stream)} stream instances at K={k}")
    return stream, updates


def audit(plan, anchor_source, choice):
    seal = load_seal()
    rows = [r for fold in plan.values() for roster in fold.values() for r in roster]
    for r in rows:
        seal.check(r)
        seal.check(dict(variant_id="libero_10/"+r["task"], init_index=r["init_index"],
                        perturbation_type="clean"))
    for r in anchor_source:
        seal.check(dict(r, perturbation_type="clean"))
    return dict(manifest_sha256=seal.manifest_sha256, sealed_hits=0, planned_entries_checked=len(rows),
                anchor_frames_checked=len(anchor_source), all_clean_partners_checked=True,
                clean_retention_matches_overnight=True,
                partitions={g: {"variant_id": f["main"][0]["variant_id"],
                                "stream_size":len(f["stream"]), "n_main":len(f["main"]),
                                "n_clean":len(f["clean"]), "stream_holdout_overlap":len(
                                    {r["init_index"] for r in f["stream"]} & {r["init_index"] for r in f["main"]})}
                            for g,f in plan.items()}, selected_noise_group=choice)


def run(model, state):
    from guard_adapt import diag_metrics as metrics
    from guard_adapt.diag_lora import unit_check
    install_sim_runtime()
    plan = schedules()
    source = sample_provenance(100)
    for row in source:
        load_seal().check(dict(row, perturbation_type="clean"))
    payload = read(OLD / "pilot/clean_anchor_pool.pkl.gz", True)
    assert payload["source"] == source and len(payload["anchors"]) == 100
    anchors = payload["anchors"]
    unit = OUT / "diag_unit_check.json"
    unit_result = json.loads(unit.read_text()) if unit.is_file() else {}
    if unit_result.get("status") != "PASS":
        state("unit_check")
        unit_result = unit_check(model, anchors, unit)
    for arm in ("C", "C+"):
        drift = unit_result["drift"][arm]
        timing = unit_result["timings"][arm]
        assert drift["steps"] == 5 and drift["monitor_max_abs"] == drift["raw_hidden_state_15_max_abs"] == 0.0
        assert timing["steps"] == 40 and timing["student_forward_batch"] == 16 and timing["peak_bytes"] > 0
    model.set_arm("Base")
    state("noise_base_screen", group="noise40_moka")
    trial = evaluate(model, WORK/"base"/"noise40_moka"/"main", plan["noise40_moka"]["main"])
    wins = sum(r["success"] for r in trial)
    noise_group = "noise40_mugs" if wins > 8 else "noise40_moka"
    choice = dict(candidate="noise40_moka", successes=wins, n=20, sr=wins/20,
                  switched=wins > 8, selected=noise_group, threshold="Base SR > 0.40")
    put_once(OUT/"noise_selection.json", choice)
    metadata = dict(noise_switch=choice, seal_audit=audit(plan, source, noise_group),
                    unit_check=json.loads(unit.read_text()))
    config = FrozenMonitor().config
    assert config["kind"] in ("dd_stall", "dd_soft", "dd_ratio60")
    journal = OUT / "diag_cells.jsonl"
    history = lines(journal)
    cells = {(r["gate"], r["group"], r["arm"]):r for r in history}
    assert len(cells) == len(history)
    groups = ["camera_view311", "camera_view158", noise_group]

    def commit(gate, group, arm, main, clean, stream, updates):
        row = metrics.summarize(main, clean, stream, updates, config)
        row.update(gate=gate, group=group, arm=arm, architecture=arm, k=len(updates))
        append(journal, row)
        cells[gate,group,arm] = row
        state("cell", gate=gate, group=group, arm=arm, k=len(updates), ood_sr=row["ood_sr"],
              clean_sr=row["clean_sr"], committed=len(cells))

    def adapt(gate, group, arm):
        if (gate, group, arm) in cells:
            return
        noisy = gate == "0C"
        folder = WORK/gate/group/arm
        fold = plan[group]
        state("adapt", gate=gate, group=group, arm=arm)
        stream, updates = train(model, group, arm, folder, fold, anchors, noisy, state)
        state("evaluation", gate=gate, group=group, arm=arm)
        main = evaluate(model, folder/"main", fold["main"])
        clean = evaluate(model, folder/"clean", fold["clean"])
        commit(gate, group, arm, main, clean, stream, updates)

    for group in [noise_group, *groups[:2]]:
        if ("0B",group,"Base") not in cells:
            state("baseline", group=group)
            fold = plan[group]
            main = evaluate(model, WORK/"base"/group/"main", fold["main"])
            clean = evaluate(model, WORK/"base"/"clean", fold["clean"])
            commit("0B", group, "Base", main, clean, [], [])
    from guard_adapt.diag_lora_verify import verify_prefix
    model.set_arm("Base")
    checked = verify_prefix(model, anchors)
    metadata["compact_prefix_check"] = {a: r["velocity_vs_native_eager"] for a,r in checked["arms"].items()}
    for group in groups:
        for arm in ("C","C+","D"):
            adapt("0B", group, arm)
    rows = [cells["0B", g, a] for g in groups for a in ("Base","C","C+","D")]
    group, arm = metrics.select_noisy(rows)
    adapt("0C", group, arm)
    noisy = cells["0C",group,arm]
    assert len(cells) == 13
    metrics.write_reports(rows, noisy_row=noisy, metadata=metadata, finished=True)
