"""Run the Phase 2B dev-only Flow correction and lock it after the online K=5 check."""
import gzip
import hashlib
import json
import math
import pickle
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from .dev_runtime import configure, progress

GROUP = "camera_view311"
ARCHIVE = Path("/home/dky/RoboDojo/outputs/guard_adapt_v3/phase2b_baselines")
DEV = ARCHIVE.parent / "phase3_fair_dev"
ORIGINAL = ARCHIVE / "cells/b2" / GROUP / "seed-0"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


WORK = DEV / "flow" / hashlib.sha256((sha(Path(__file__)) + sha(Path(__file__).with_name("flowdagger_fair.py"))).encode()).hexdigest()[:16]


def selections(pools):
    # Use the same eight full chunks as the Phase 2B diagnostic, selected only by length.
    samples = []
    for pick in (0, -1):
        for rec, pairs in pools:
            full = [i for i, (_, a) in enumerate(pairs) if len(a) == 10]
            if full:
                idx = full[pick]
                key = (rec["instance_id"], idx)
                if len(samples) < 8 and key not in [s[0] for s in samples]:
                    samples.append((key, rec, pairs[idx]))
    assert len(samples) == 8
    return samples


def compare_rules(model, pools, guard):
    from guard_adapt.screen_shifts_and_probe import stable_seed
    from guard_adapt.v3 import paired_eval as pe
    from guard_adapt.v3.inventory_v3 import write
    evidence, errors, norm = [], {7: [], 32: []}, []
    for (identifier, offset), rec, pair in selections(pools):
        pe.check(rec["instance"])
        assert guard.sealed_hits == 0
        seed = stable_seed("policy", rec["instance"]["seed"], rec["first_alarm"] + offset)
        obs, a = pair
        state = model.prepare(obs).state[0].cpu().numpy()
        decoded = model.native._output_transform(dict(state=state, actions=model.normalize(a)[0].cpu().numpy()))["actions"]
        norm.append(float(np.max(np.abs(decoded[:len(a)] - a))))
        _, _, _, err = model.invert([pair], verify_seeds=[seed])
        for d in errors:
            errors[d].append(err[d][0])
        evidence.append(dict(instance_id=identifier, dense_offset=offset, policy_noise_seed=seed))
    rules = {}
    for d, values in errors.items():
        joined = np.concatenate(values)
        rules[str(d)] = dict(pooled_physical_mae=float(joined.mean()), per_sample_mae=[float(z.mean()) for z in values],
                             per_coordinate_mae=joined.mean(0).tolist(), steps_each_direction=10,
                             tail="independent rollout Gaussian" if d == 7 else "complete inferred 32D latent")
    scores = {int(k): v["pooled_physical_mae"] for k,v in rules.items()}
    assert all(math.isfinite(x) for x in scores.values())
    best = min(scores, key=scores.get)
    result = dict(rules=rules, selected_dimensions=best, samples=evidence, normalization_max_abs=max(norm),
                  selection="lowest pooled physical seven-coordinate MAE under shared initial_noise/decode at oracle inverse latent",
                  passed=scores[best] < .05 and max(norm) < 1e-5)
    write(WORK / "inversion.json", result)
    assert result["passed"], result
    return result


def tune(model, pools, dimensions, guard):
    import torch
    from guard_adapt.v3.inventory_v3 import write
    from guard_adapt.v3 import paired_eval as pe
    for rec, _ in pools:
        pe.check(rec["instance"])
    train = [pair for _, group in pools[:3] for pair in group[::4]]
    val = [pair for _, group in pools[3:] for pair in group[::4]]
    assert train and val and guard.sealed_hits == 0
    trials = []
    for lr in (.0003, .001):
        for steps in (50, 100):
            for prior in (.001, .01):
                cfg = dict(dimensions=dimensions, lr=lr, steps=steps, prior=prior)
                path = WORK / "trials" / f"lr{lr}-s{steps}-p{prior}.json"
                if path.is_file():
                    trial = read(path)
                    assert trial["config"] == cfg
                else:
                    progress("flow_dev_trial", **cfg)
                    model.head = None
                    model.locked = cfg
                    fit = model.fit(train, [], 713)
                    x, y, mask = model.dataset(val)
                    with torch.no_grad():
                        residual = (model.head(x) - y[:, :, :dimensions]).square()
                        mse = (residual.mean(-1) * mask).sum() / mask.sum()
                        mse7 = (residual[:, :, :7].mean(-1) * mask).sum() / mask.sum()
                    trial = dict(config=cfg, validation_mse=mse.item(), validation_first7_mse=mse7.item(),
                                 n_train=len(train), n_validation=len(val), fit=fit)
                    assert math.isfinite(trial["validation_mse"])
                    write(path, trial)
                trials.append(trial)
    return min(trials, key=lambda t:t["validation_mse"]), trials


def conditioning(model, pools):
    import torch
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.baselines.flowdagger_noise import FlowPolicy, LatentHead
    from guard_adapt.clean_pools import roster as clean_dev_roster
    # Only read instructions from admitted development metadata for this perturbation.
    # No clean observation, policy output, or action label enters training.
    prompts = sorted({prompt for _, prompt, _ in clean_dev_roster()})
    assert len(prompts) > 1
    with (ORIGINAL / "head-5.pkl").open("rb") as stream:
        original = pickle.load(stream)
    rows = []
    with torch.no_grad():
        old = None
        for (identifier, offset), rec, (obs, _) in selections(pools):
            pv.check(rec["instance"])
            shared = model.encode_frozen_vision(model.prepare(obs))
            prompt = next(p for p in prompts if p != obs["prompt"])
            changed = model.encode_frozen_vision(model.prepare(dict(obs, prompt=prompt)))
            views = shared.images
            if old is None:
                old = LatentHead(views[0].shape[-1]).to(model.device)
                old.load_state_dict(original)
            reference = model.head(model.features(shared))
            ref_old = old(FlowPolicy.features(model, shared))
            perturbations = {"prompt":changed}
            for name, axis in (("horizontal", 2), ("vertical", 1)):
                grid = views[0].reshape(1, 16, 16, -1).flip([axis]).reshape_as(views[0])
                perturbations[name] = replace(shared, images=(grid, *views[1:]))
            row = dict(instance_id=identifier, offset=offset, prompt=obs["prompt"], alternative_prompt=prompt)
            for name, alternate in perturbations.items():
                proposed = model.head(model.features(alternate))
                old_output = old(FlowPolicy.features(model, alternate))
                row[name] = dict(fair_mean_abs_delta=(proposed[:, :, :7] - reference[:, :, :7]).abs().mean().item(),
                                 old_mean_abs_delta=(old_output - ref_old).abs().mean().item())
            rows.append(row)
        val = [example for _, group in pools[3:] for example in group[::4]]
        x, y, valid = model.dataset(val)
        channels, language_dim = model.feature_dims
        views, prompt_state = x.split([32 * channels, language_dim + 8], dim=-1)
        grid = views.reshape(len(x), 2, channels, 4, 4)
        def mse7(prediction):
            per_tick = (prediction[:, :, :7] - y[:, :, :7]).square().mean(-1)
            return ((per_tick * valid).sum() / valid.sum()).item()
        alignment = {}
        for name, variant in (("original_grid", grid), ("reflect_x", grid.flip([-1])), ("reflect_y", grid.flip([-2]))):
            new_inputs = torch.cat([variant.flatten(1), prompt_state], dim=-1)
            old_inputs = torch.cat([variant.mean((-2,-1)).flatten(1), x[:, -8:]], dim=-1)
            alignment[name] = dict(fair_mse7=mse7(model.head(new_inputs)), old_mse7=mse7(old(old_inputs)))
    summary = {c:{m:mean(r[c][m] for r in rows) for m in ("fair_mean_abs_delta","old_mean_abs_delta")}
               for c in ("prompt","horizontal","vertical")}
    return dict(interventions="swap real development instruction at fixed observation, and reflect first view's SigLIP grid on each axis",
                unit="mean absolute difference of the first seven learned latent coordinates",
                interpretation="input sensitivity; online paired SR below measures task performance",
                old_head_sha256=sha(ORIGINAL / "head-5.pkl"), per_sample=rows, summary=summary,
                validation_spatial_alignment=dict(source="archived deployments 4–5; ordered versus reflected tile features in both views",
                                                 samples=len(val), results=alignment),
                passed=all(v["fair_mean_abs_delta"] > 1e-6 + v["old_mean_abs_delta"] and v["old_mean_abs_delta"] < 1e-5
                           for v in summary.values()))


def online(model, config, guard, pools, backbone_before):
    import torch
    from guard_adapt import diag_rollout
    from guard_adapt.pilot_data import seed
    from guard_adapt.v3 import paired_eval as pe, paired_v3 as pv
    from guard_adapt.v3.baselines.online import store_payload
    from guard_adapt.v3.inventory_v3 import write
    from .flowdagger_fair import backbone_sha256
    folder = WORK / "online" / GROUP / "seed-0"
    protocol = dict(group=GROUP, seed=0, target=5, config=config, fold=pv.plans()[GROUP],
                    init_seed=seed("diag-init","C",GROUP), backbone_sha256=backbone_before)
    pv._immutable(folder / "protocol.json", protocol)
    final = folder / "stream.json"
    if not final.exists():
        model.set_arm("Flow", protocol["init_seed"])
        model.locked = config
        h_all, s_all, ledger = [], [], []
        k = 0
        for i, row in enumerate(protocol["fold"]["stream"]):
            pe.check(row)
            assert guard.sealed_hits == 0
            start, end = folder/f"deployed-{i:03d}.json", folder/f"stream-{i:03d}.json"
            data = folder/f"samples-{i:03d}.pkl.gz"
            progress("flow_dev_deployment", episode=i+1, actual_k=k)
            if start.exists():
                rec = read(start)
                pv._check_record(rec,row)
                if rec.get("data"):
                    assert rec["data"] == data.name and sha(data) == rec["samples_sha256"]
                    with gzip.open(data,"rb") as payload:
                        h, s = pickle.load(payload)
                else:
                    h, s = [], []
            else:
                rec, h, s = diag_rollout.deploy(model,row,noisy=False)
                pv._check_record(rec,row)
                if h or s:
                    store_payload(data,(h,s))
                    rec.update(data=data.name,samples_sha256=sha(data))
                write(start,rec)
            assert guard.sealed_hits == 0 and rec["human_samples"] == len(h) and rec["success_samples"] == len(s)
            h_all.extend(h)
            s_all.extend(s)
            rec["update"] = None
            if rec["effective_update"]:
                k += 1
                update = model.fit(h_all,s_all,seed("diag-update",GROUP,"Flow",k))
                rec["update"] = dict(update,weights_sha256=model.digest())
            if end.exists():
                saved = read(end)
                assert saved["instance"] == row and saved["effective_update"] == rec["effective_update"]
                if rec["effective_update"]:
                    assert saved["update"]["weights_sha256"] == rec["update"]["weights_sha256"]
                rec = saved
            else:
                write(end,rec)
            ledger.append(rec)
            if k == 5:
                break
        assert k == 5, f"Dev stream exhausted after {k} effective updates"
        store_payload(folder/"head-5.pkl", model.export_head())
        cohorts = {}
        original = read(ORIGINAL/"k5/cell.json")
        torch.cuda.reset_peak_memory_stats()
        for cohort in ("main","clean"):
            def heartbeat(event, **details):
                progress("flow_dev_"+event, cohort=cohort, **details)
            episodes = pe.evaluate(model, folder / "k5" / cohort, protocol["fold"][cohort], heartbeat)
            assert guard.sealed_hits == 0
            result = pe.summary(episodes)
            cohorts[cohort] = dict(sr=result["sr"], episodes=result["episodes"], old_sr=original[cohort]["sr"],
                                   paired_vs_old=pe.paired(result, original[cohort]))
            if cohort == "clean":
                old_by_key = {(r["instance_id"],r["seed"]):r["success"] for r in original[cohort]["episodes"]}
                by_task = {}
                for rec in episodes:
                    entry = by_task.setdefault(rec["instance"]["task"], dict(n=0, fair_success=0, old_success=0))
                    entry["n"] += 1
                    entry["fair_success"] += int(rec["success"])
                    entry["old_success"] += int(old_by_key[rec["instance_id"], rec["instance"]["seed"]])
                cohorts[cohort]["per_task"] = by_task
        peak = torch.cuda.max_memory_allocated() / 2**30
        updates = [r["update"] for r in ledger if r["effective_update"]]
        diagnostic = conditioning(model, pools)
        model.check_backbone()
        after = backbone_sha256(model)
        assert after == backbone_before and guard.sealed_hits == 0
        result = dict(actual_k=k, cohorts=cohorts, n_stream=len(ledger), calls=sum(r["called"] for r in ledger),
                      rescue_steps=sum(r["human_steps"] for r in ledger), update_details=updates,
                      mean_update_seconds=mean(u["seconds"] for u in updates),
                      peak_training_GiB=max(u["peak_bytes"] for u in updates) / 2**30, peak_evaluation_GiB=peak,
                      sealed_hits=0, conditioning=diagnostic, backbone_after_sha256=after)
        write(final,result)
    for item in folder.glob("samples-*.pkl.gz"):
        item.unlink()
    result = read(final)
    assert result["backbone_after_sha256"] == backbone_before and result["sealed_hits"] == guard.sealed_hits == 0
    return result


def main():
    guard = configure()
    # Importing pi05 and historical helpers configures their runtime. Isolate first.
    from .flowdagger_fair import FairFlowPolicy, backbone_sha256, load_lock
    from guard_adapt.v3 import paired_v3 as pv
    from guard_adapt.v3.inventory_v3 import write
    path = DEV / "flowdagger_fair_lock.json"
    if path.exists() and read(path)["status"] == "PASS":
        print(load_lock(path), flush=True)
        return
    progress("flow_dev_start")
    model = FairFlowPolicy()
    model.set_arm("Flow", 617)
    folder, records = pv._prefix(GROUP,"C",5)
    pools = []
    for rec in records:
        pv.check(rec["instance"])
        if rec["effective_update"]:
            h, _ = pv._load_data(folder,rec)
            pools.append((rec,h))
    assert len(pools) == 5 and guard.sealed_hits == 0
    model_path = Path(__file__).with_name("flowdagger_fair.py")
    pv._immutable(WORK/"inputs.json",dict(source=sha(model_path), train_program=sha(Path(__file__)),
                  deployments=[dict(instance=r["instance"], data=r["data"], sha256=sha(folder/r["data"])) for r,_ in pools]))
    before = backbone_sha256(model)
    inversion = compare_rules(model,pools,guard)
    best, trials = tune(model,pools,inversion["selected_dimensions"],guard)
    progress("flow_dev_tuned", config=best["config"], validation_mse=best["validation_mse"],
             mae=inversion["rules"][str(inversion["selected_dimensions"])]["pooled_physical_mae"])
    result = online(model,best["config"],guard,pools,before)
    diagnostic = result.pop("conditioning")
    after = result.pop("backbone_after_sha256")
    model.check_backbone()
    assert guard.sealed_hits == result["sealed_hits"] == 0 and before == after
    lock = dict(status="PASS" if diagnostic["passed"] else "FAILED_CONDITIONING", sealed_hits=guard.sealed_hits,
                locked_configuration=best["config"], source="camera_view311 Phase 2B development, seed 0",
                training=[r["instance_id"] for r,_ in pools[:3]], validation=[r["instance_id"] for r,_ in pools[3:]],
                tuning="dense stride four, rescue labels only; mean squared error across strictly valid action timesteps",
                inversion=inversion, trials=trials, validation_mse=best["validation_mse"],
                validation_first7_mse=best["validation_first7_mse"],
                original_tuned_first7_mse=min(v["validation_mse"] for v in read(ARCHIVE/"b2_flowdagger.json")["tuning"]),
                conditioning=diagnostic,
                online=result, evidence_root=str(WORK.relative_to(DEV)), backbone_before_sha256=before, backbone_after_sha256=after, all_backbone_gradients_none=True,
                trainable_backbone_parameters=0, backbone_parameters=sum(p.numel() for p in model.net.parameters()),
                architecture="shared affine 1x1 over two ordered 4x4 tile grids, masked prompt projection, first eight state coordinates",
                optimizer=dict(name="AdamW", betas=[.9,.999], weight_decay=.01, eps=1e-8,
                               clip_grad_norm=1., batch=32, human_when_replay=21, success_when_replay=11,
                               init_seed_offline=617, fit_seed_offline=713, training_precision="float32",
                               saved_head_precision="CPU bfloat16", head_parameters=result["update_details"][-1]["trainable_head_parameters"]),
                implementation_sha256=sha(model_path))
    write(path,lock)
    load_lock(path)
    progress("flow_dev_lock_passed", validation_mse=best["validation_mse"], main=result["cohorts"]["main"]["sr"],
             clean=result["cohorts"]["clean"]["sr"])


if __name__ == "__main__":
    main()
