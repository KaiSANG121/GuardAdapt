"""Gate 0B/C paired online pilot with one resident policy and durable episode/cell commits."""
import json

from guard_adapt.clean_pools import clean_examples, clean_observations, sample_provenance
from guard_adapt.gate0a_v2 import FrozenMonitor
from guard_adapt.interventions import deploy
from guard_adapt.pilot_data import append, dump, ident, json_file, lines, read, schedules, seed
from guard_adapt.runtime import OUTPUT
from guard_adapt.screen_shifts_and_probe import autonomous_many
from guard_adapt.seal import load_seal

WORK = OUTPUT / "pilot"
JOURNAL = OUTPUT / "gate0b_cells.jsonl"
K_VALUES = (0,1,3,5)


def anchors_for(model):
    """Freeze base endpoints before adapting any arm. Keep ground truth actions in a separate code path."""
    path = WORK / "clean_anchor_pool.pkl.gz"
    source = sample_provenance(100)
    for row in source:
        load_seal().check(dict(row,perturbation_type="clean"))
    if path.exists():
        payload = read(path,True)
        assert payload["source"] == source
        return payload["anchors"]
    anchors = [model.make_anchor(obs,seed("base-endpoint",i)) for i,obs in enumerate(clean_observations(100))]
    assert len(anchors)==100
    dump(path,dict(anchors=anchors,source=source),True)
    json_file(WORK / "clean_anchor_source.json",source)
    return anchors


class PairedInference:
    """Keep the tensor batch shape fixed even when the last evaluation lanes finish."""
    width = 4

    def __init__(self, policy):
        self.policy = policy

    def predict_many(self, observations, seeds):
        n = len(observations)
        assert 0 < n <= self.width
        padded = list(observations) + [observations[-1]] * (self.width - n)
        draws = list(seeds) + [seeds[-1]] * (self.width - n)
        return self.policy.predict_many(padded, draws)[:n]

    def predict(self, observation, seed):
        return self.predict_many([observation], [seed])[0]


def evaluations(model, folder, schedule):
    path = folder / "eval.jsonl"
    records = {r["instance_id"]:r for r in lines(path)}
    by_id = {ident(row):row for row in schedule}
    def commit(record):
        row = record["instance"]
        key = ident(row)
        assert key in by_id and row == by_id[key] and key not in records
        load_seal().check(row)
        r = {**record, "instance_id":key}
        append(path,r)
        records[key]=r
    for row in schedule:
        load_seal().check(row)
        if ident(row) in records:
            assert records[ident(row)]["instance"] == row
    autonomous_many(PairedInference(model),[r for r in schedule if ident(r) not in records],commit,
                    batch_size=PairedInference.width)
    return [records[ident(r)] for r in schedule]


def baseline(model, gid, fold):
    base = WORK / "frozen"
    return (evaluations(model,base/gid/"main",fold["main"]),
            evaluations(model,base/"clean",fold["clean"]),
            evaluations(model,base/gid/"bonus",fold["bonus"]))


def verify_schedule(plan):
    path = WORK / "schedules.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan, "Schedules changed during resume"
    else:
        json_file(path,plan)


def load_stream(folder):
    records = lines(folder / "stream.jsonl")
    humans, successes, updates = [],[],[]
    for index,r in enumerate(records):
        load_seal().check(r["instance"])
        assert r["instance_id"] == ident(r["instance"])
        if r.get("data"):
            h,s = read(folder/r["data"],True)
            assert len(h)==r["human_samples"] and len(s)==r["success_samples"]
            assert not s or (r["success"] is True and not r["called"] and r["autonomous_success"])
            humans.extend(h)
            successes.extend(s)
        if r.get("update") is not None:
            updates.append(r["update"])
    return records,humans,successes,updates


def run_arm(model, gid, fold, arm, arch, anchor, clean_replay, base_data, cells, metrics, *, noisy=False):
    folder = WORK / gid / arm
    folder.mkdir(parents=True,exist_ok=True)
    targets = (5,) if noisy else K_VALUES
    if all((gid,arm,k) in cells for k in targets):
        return
    model.set_arm(arch,seed=seed("initial-adapter",arch,gid))
    stream,human,success,updates = load_stream(folder)
    assert [ident(r) for r in fold["stream"][:len(stream)]] == [r["instance_id"] for r in stream]
    k = sum(r["called"] for r in stream)
    if updates:
        model.import_adapters(read(folder/f"adapter-{k}.pkl"))
    config = FrozenMonitor().config

    def evaluate():
        if k not in targets or (gid,arm,k) in cells:
            return
        if k == 0 or arm == "Base":
            main,clean,bonus = base_data
            source="same frozen policy and paired seeds; Step 2 verified zero-init equality"
        else:
            group = folder / ("k"+str(k))
            main = evaluations(model,group/"main",fold["main"])
            clean = evaluations(model,group/"clean",fold["clean"])
            bonus = evaluations(model,group/"bonus",fold["bonus"])
            source="complete unassisted rollouts"
        row = metrics.summarize(main,clean,bonus,stream,updates,config)
        row.update(group=gid,arm=arm,k=k,architecture=arch,evaluation_source=source)
        append(OUTPUT/"gate0c_cells.jsonl" if noisy else JOURNAL,row)
        cells[gid,arm,k]=row
        print("Committed",gid,arm,k,"main SR",row["ood_sr"],flush=True)

    evaluate()
    for idx in range(len(stream),len(fold["stream"])):
        if k==5:
            break
        r,h,s = deploy(model,fold["stream"][idx],noisy=noisy)
        human.extend(h)
        success.extend(s)
        r["data"] = None
        r["update"] = None
        if h or s:
            r["data"] = f"samples-{idx}.pkl.gz"
            dump(folder/r["data"],(h,s),True)
        if r["called"]:
            k += 1
            if arm != "Base":
                use_anc = arm not in ("Abl-NoAnc","Abl-CleanReplay")
                stats = model.update(human,anchors=anchor if use_anc else (),
                                     clean_replay=clean_replay if arm=="Abl-CleanReplay" else (),
                                     success_replay=success if arm != "Abl-NoAnc" else (),
                                     steps=100,seed=seed("update",gid,arch,k))
                r["update"] = stats
                updates.append(stats)
                dump(folder/f"adapter-{k}.pkl",model.export_adapters())
        append(folder/"stream.jsonl",r)
        stream.append(r)
        print("Stream",gid,arm,len(stream),"K",k,flush=True)
        evaluate()
    if k<5:
        json_file(folder/"stream_exhausted.json",{"actual_k":k,"eligible_stream":len(stream),
                  "missing_k":[v for v in targets if v>k],
                  "reason":"All nonsealed disjoint deployment instances consumed without enough alarms."})


def run(model, state):
    from guard_adapt import pilot_metrics as metrics
    import xml.etree.ElementTree as ET
    tests = ET.parse(OUTPUT/"step2_junit.xml").findall(".//testcase")
    assert len(tests)==5 and all(not any(c.tag in {"error","failure","skipped"} for c in t) for t in tests)
    selected = json.loads((OUTPUT/"selected_shifts.json").read_text())
    groups = selected["groups"]
    plan = schedules(groups)
    verify_schedule(plan)
    state("gate0b","running",groups=list(plan))
    model.set_arm("Base")
    anchors = anchors_for(model)
    base = {gid:baseline(model,gid,fold) for gid,fold in plan.items()}
    history = lines(JOURNAL)
    cells = {(r["group"],r["arm"],r["k"]):r for r in history}
    assert len(cells) == len(history)

    for gid,fold in plan.items():
        for arm in ("Base","A","B","C","D"):
            run_arm(model,gid,fold,arm,arm,anchors,(),base[gid],cells,metrics)
    best = metrics.choose_best(list(cells.values()))
    clean = clean_examples(100)
    for gid,fold in plan.items():
        for arm in ("Abl-NoAnc","Abl-CleanReplay"):
            run_arm(model,gid,fold,arm,best,anchors,clean,base[gid],cells,metrics)
    rows = list(cells.values())
    metrics.write_reports(rows,best=best)
    gid = metrics.choose_noisy_group(rows,best)
    state("gate0c","running" if gid is not None else "skipped",group=gid,best_zd=best)
    noisy_row=None
    if gid is not None:
        extra = {(r["group"],r["arm"],r["k"]):r for r in lines(OUTPUT/"gate0c_cells.jsonl")}
        run_arm(model,gid,plan[gid],"Gate0C",best,anchors,(),base[gid],extra,metrics,noisy=True)
        noisy_row=extra.get((gid,"Gate0C",5))
    metrics.write_reports(rows,best=best,noisy_row=noisy_row,finished=True)

