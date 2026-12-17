"""Lock all four candidate partitions before the first outcome is observed."""
from collections import defaultdict
import json
from guard_adapt.env_loader import catalog, make_instance
from guard_adapt.pilot_data import ident, json_file, seed
from guard_adapt.seal import load_seal
from guard_adapt.runtime import ROOT

OLD = ROOT / "outputs/guard_adapt_gate0"
OUT = ROOT / "outputs/guard_adapt_diag"
NAMES = {
    "camera_view311": "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate_view_311_0_100_0_0_initstate_0",
    "camera_view158": "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_view_0_0_158_0_0_initstate_0",
    "noise40_moka": "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_view_0_0_100_0_0_initstate_0_noise_40",
    "noise40_mugs": "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate_view_0_0_100_0_0_initstate_0_noise_40",
}


def schedules():
    seal = load_seal()
    catalog_by_name = {r["name"]: r for r in catalog()}
    old_plan = json.loads((OLD / "pilot/schedules.json").read_text())
    clean = next(iter(old_plan.values()))["clean"]
    assert len({ident(r) for r in clean}) == 20 and all(f["clean"] == clean for f in old_plan.values())
    for r in clean:
        seal.check(r)
    anchor_source = json.loads((OLD / "pilot/clean_anchor_source.json").read_text())
    anchor_keys = {(r["variant_id"], r["init_index"]) for r in anchor_source}
    assert not anchor_keys.intersection((r["variant_id"], r["init_index"]) for r in clean)
    historical_stream = defaultdict(set)
    screened = defaultdict(set)
    for file in (OLD / "pilot").glob("*/*/stream.jsonl"):
        for line in file.read_text().splitlines():
            r = json.loads(line)["instance"]
            historical_stream[r["variant_id"]].add(r["init_index"])
    for line in (OLD / "step1_episodes.jsonl").read_text().splitlines():
        r = json.loads(line)["instance"]
        screened[r["variant_id"]].add(r["init_index"])
    plans = {}
    for gid, name in NAMES.items():
        e = catalog_by_name[name]
        v = e["variant_id"]
        pristine = "libero_10/" + e["task"]
        reserved = {r["init_index"] for r in clean if r["variant_id"] == pristine}
        eligible = set(range(50)) - reserved - screened[v]
        eligible = {i for i in eligible if (pristine, i) not in seal.sealed_clean_pairs}
        holdout = eligible - historical_stream[v] - {i for variant, i in anchor_keys if variant == pristine}
        initial_main = {r["init_index"] for f in old_plan.values() for r in f["main"] if r["variant_id"] == v}
        # Extend the historical holdout when possible and keep the exact same policy and environment seeds.
        main_ids = sorted(holdout, key=lambda i: (i not in initial_main, i < 20, i))[:20]
        stream_ids = sorted(eligible - set(main_ids), key=lambda i: seed("diag-stream", gid, i))
        assert len(main_ids) == 20 and len(stream_ids) >= 5
        main = [make_instance(e, i, seed("holdout", v, i)) for i in main_ids]
        stream = [make_instance(e, i, seed("deployment", v, i)) for i in stream_ids]
        assert not ({r["init_index"] for r in main} & {r["init_index"] for r in stream})
        plans[gid] = dict(main=main, stream=stream, clean=clean)
    path = OUT / "schedules.json"
    if path.exists():
        assert json.loads(path.read_text()) == plans
    else:
        json_file(path, plans)
    return plans


if __name__ == "__main__":
    for group, fold in schedules().items():
        print(group, len(fold["stream"]), [r["init_index"] for r in fold["main"]])
