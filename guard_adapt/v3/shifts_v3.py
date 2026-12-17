"""Preregister isolated clean/reset and transfer pairs from published metadata."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from guard_adapt.v3.inventory_v3 import OUT, ROOT, write
from guard_adapt.v3.seal_v3 import SealV3, rank

GATE=ROOT/"outputs/guard_adapt_gate0"
DIAG=ROOT/"outputs/guard_adapt_diag"
E=ROOT/"outputs/guard_adapt_diag_e"

def frozen(path,generate):
    if path.is_file():
        return json.loads(path.read_bytes())
    doc=generate()
    write(path,doc)
    return doc

@lru_cache(maxsize=1)
def _catalog():
    from guard_adapt.env_loader import catalog
    return sorted(catalog(),key=lambda r:r["variant_id"])

@lru_cache(maxsize=1)
def anchor_pairs():
    return {(r["variant_id"],r["init_index"]) for r in json.loads((GATE/"pilot/clean_anchor_source.json").read_bytes())}

def init_ids(task, key, n):
    clean="libero_10/"+task
    guard=SealV3.from_disk()
    blocked=guard.sealed_clean_pairs | anchor_pairs()
    ids=sorted((i for i in range(50) if (clean,i) not in blocked),key=lambda i:rank("shifts",key,task,i))
    assert len(ids)>=n,(task,n)
    return ids[:n]

def roster(entry, indices, key):
    from guard_adapt.env_loader import make_instance
    from guard_adapt.pilot_data import seed
    return [make_instance(entry,i,seed("v3",key,entry["task"],i)) for i in indices]

def recover_cell(call,state,label,errors):
    """Keep other predeclared cells runnable after an exhausted per-arm memory retry."""
    import gc
    import time
    import torch
    for attempt in (1,2):
        try:
            return call()
        except torch.OutOfMemoryError as exc:
            message=str(exc)
        state("shift_oom",cell=label,attempt=attempt,reason=message)
        gc.collect()
        torch.cuda.empty_cache()
        if attempt==1:
            time.sleep(15)
    errors.append(dict(cell=label,status="FAIL",reason=message))
    return None

def match_shift_clean(active,clean):
    from guard_adapt.v3.paired_eval import paired
    def keyed(summary):
        rows=[]
        for e in summary["episodes"]:
            variant, idx=e["instance_id"].split("#init=")
            base=variant.split("_view_")[0]
            rows.append(dict(e,instance_id=base+"#init="+idx))
        return dict(summary,episodes=rows)
    return paired(keyed(active),keyed(clean))

def init_plan():
    rows=[r for r in _catalog() if r["perturbation_type"]=="init_state"]
    out=[]
    for family in ("KITCHEN_", "LIVING_ROOM_"):
        tasks=sorted({r["task"] for r in rows if r["task"].startswith(family)},key=lambda t:rank("init-task",t))
        def coverage(t):
            return len({r["difficulty_level"] for r in rows if r["task"]==t})
        task=max(tasks,key=coverage)
        options=[r for r in rows if r["task"]==task]
        clean=next(r for r in _catalog() if r["name"]==task)
        ids=init_ids(task,"init-pairs",10)
        chosen=[]
        for difficulty in (1,3,5):
            entry=min((r for r in options if r not in chosen),key=lambda r:(abs(r["difficulty_level"]-difficulty),rank("init",r["variant_id"])))
            chosen.append(entry)
            out.append(dict(entry=entry,shift=roster(entry,ids,"init-screen"),clean=roster(clean,ids,"init-screen")))
    return out

def run_initial_states(model,state):
    # The recipe phase has finished. Refresh later CPU orchestration without reloading GPU weights.
    import importlib
    from guard_adapt.v3 import paired_v3
    importlib.reload(paired_v3)
    from guard_adapt.v3.paired_eval import evaluate,summary
    folder=OUT/"initial_states"
    plan=frozen(folder/"schedule.json",init_plan)
    model.set_arm("Base")
    rows, errors=[], []
    result_path=OUT/"part3_init_state_screen.json"
    for spec in plan:
        entry=spec["entry"]
        clean=recover_cell(lambda:summary(evaluate(model,folder/entry["task"]/"clean",spec["clean"],state)),state,entry["task"]+" clean",errors)
        active=recover_cell(lambda:summary(evaluate(model,folder/entry["name"],spec["shift"],state)),state,entry["name"],errors)
        if not clean or not active:
            write(result_path,dict(status="RUNNING",rows=rows,errors=errors))
            continue
        pair=match_shift_clean(active,clean)
        rows.append(dict(variant_id=entry["variant_id"],base_task=entry["task"],classification_difficulty=entry["difficulty_level"],
                         base=active,clean=clean,paired=pair,drop_pp=-pair["delta_pp"]))
        write(result_path,dict(status="RUNNING",rows=rows))
        state("initial_state_variant",variant=entry["name"],n=len(rows),total=len(plan))
    top=sorted(rows,key=lambda r:(-r["drop_pp"],r["base"]["sr"]["fraction"],r["variant_id"]))[:3]
    result=dict(status="FAIL" if errors else "PASS" if all(r["drop_pp"]>0 for r in top) else "WARN",rows=rows,errors=errors,
                top3=[dict(variant_id=r["variant_id"],drop_pp=r["drop_pp"],positive_drop=r["drop_pp"]>0) for r in top],
                n_shifted=len(rows)*10,n_unique_clean=len({r["base_task"] for r in rows})*10,planned_shifted=60,
                reset="沿用 libero_probe.sim_variants 的 Panda 型号和七关节偏移校验。先验封存检查后只读取一个归档初态，覆盖七关节 qpos、清零对应 qvel，复核至 1e-10，随后按历史协议静置十步。",
                pairing="两项基础任务各抽三个难度层，每任务十个固定初态与种子；同任务的干净对照仅运行一次。正掉点为干净 SR 减偏移 SR。",
                expert="初态偏移改变实际关节位形，去掉外观变化的同步渲染无法生成新恢复动作。可行方案是由操作者只看与部署相同的双 RGB 与 8 维本体状态，在报警后以末端增量控制示教。可先用冻结基座在相同公开观测上提议动作，由操作者接管。此次仅评估方案可行性，未采集或验证真人专家成功率。")
    write(result_path,result)
    return result

def coords(entry):
    s=entry["shift_id"].removeprefix("view_").split("_initstate_")[0]
    return list(map(int,s.split("_")))

def angular(d):
    return (d+180)%360-180

def delta(a,b):
    return [angular(b[0]-a[0]),angular(b[1]-a[1]),b[2]-a[2]]

def transfer_plan():
    plans=json.loads((E/"schedules_e.json").read_bytes())
    catalog=_catalog()
    used_anchor_tasks={v.split("/",1)[1] for v,i in anchor_pairs()}
    plan=[]
    for group,n in (("noise40_moka",4),("camera_view311",2),("camera_view358",2)):
        src=plans[group]["stream"][0]
        # Exclude every task seen in the OOD training stream and in the 100-frame anchor pool.
        train_tasks=used_anchor_tasks|{r["task"] for r in plans[group]["stream"]}
        kind=src["perturbation_type"]
        eligible=[r for r in catalog if r["perturbation_type"]==kind and r["task"] not in train_tasks]
        source_coords=coords(src) if kind=="camera" else None
        if kind=="noise":
            rows=[r for r in eligible if r["shift_id"]==src["shift_id"]]
            rows.sort(key=lambda r:rank("transfer-noise",r["name"]))
        else:
            def distance(r):
                c=coords(r)
                d=delta(source_coords,c)
                return (sum(x*x for x in d),sum(angular(b-a)**2 for a,b in zip(source_coords[3:],c[3:])),rank("nearest",r["name"]))
            rows=sorted(eligible,key=distance)
        chosen=set()
        for entry in rows:
            if entry["task"] in chosen:
                continue
            chosen.add(entry["task"])
            ids=init_ids(entry["task"],("transfer",group,entry["name"]),10)
            tc=coords(entry) if source_coords else None
            diff=delta(source_coords,tc) if tc else None
            plan.append(dict(kind=kind,source_group=group,source_variant=src["variant_id"],target_variant=entry["variant_id"],
                             excluded_training_tasks=sorted(train_tasks),target_task=entry["task"],source_coordinates=source_coords,
                             target_coordinates=tc,coordinate_delta=diff,distance=math.sqrt(sum(x*x for x in diff)) if diff else None,
                             tie_break="wrist angle squared distance, then stable SHA256 rank",schedule=roster(entry,ids,"zero-shot/"+group)))
            if len(chosen)==n:
                break
        assert len(chosen)==n, (group,sorted(chosen))
    return plan

def transfer_adapter(group):
    # For the four C curves the selected late recipe trains each group independently.
    # If the Clean criterion fails, pre-existing genuine trained policies still allow an independently labeled transfer test.
    p4=OUT/"part4_paired_matrix.json"
    cells=json.loads(p4.read_bytes())["cells"] if p4.exists() else []
    for c in cells:
        if c["group"]==group and c["label"]=="C-tuned" and c["arm"]=="C" and c["k"]==10 and c["status"]=="PASS":
            p=Path(c["adapter_path"])
            assert p.is_file()
            return p,10,"v3 locked"
    p=E/"cells"/group/"C/adapter-10.pkl"
    if p.is_file():
        return p,10,"historical C"
    p=DIAG/"cells/0B"/group/"C/adapter-5.pkl"
    if p.is_file() and group.startswith("camera"):
        return p,5,"historical C; K10 unavailable"
    raise FileNotFoundError(f"No eligible C adapter for {group}")

def verify_training_inputs(group,k):
    from guard_adapt.v3.paired_v3 import plans
    from guard_adapt.v3.paired_eval import check
    for r in plans()[group]["stream"]:
        check(r)
    guard=SealV3.from_disk()
    for variant,i in anchor_pairs():
        guard.assert_open(variant,i)
    assert k in (5,10)

def run_transfer(model,state):
    from guard_adapt.v3.paired_eval import evaluate,summary,paired
    from guard_adapt.v3.paired_v3 import load_adapter
    folder=OUT/"transfer"
    plan=frozen(folder/"schedule.json",transfer_plan)
    result_path=OUT/"part6_transfer.json"
    rows, errors=[], []
    for spec in plan:
        group=spec["source_group"]
        target=folder/group/spec["target_variant"].split("/")[1]
        ckpt,k,source=transfer_adapter(group)
        verify_training_inputs(group,k)
        model.set_arm("Base")
        base=recover_cell(lambda:summary(evaluate(model,target/"Base",spec["schedule"],state)),state,str(target/"Base"),errors)
        load_adapter(model,ckpt,bypass=True)
        assert model.arm=="C"
        active=recover_cell(lambda:summary(evaluate(model,target/"C",spec["schedule"],state)),state,str(target/"C"),errors)
        if not base or not active:
            write(result_path,dict(status="RUNNING",rows=rows,errors=errors))
            continue
        rows.append(dict({key:v for key,v in spec.items() if key!="schedule"},adapter_path=str(ckpt),adapter_source=source,
                         adapter_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),k=k,base=base,adapted=active,paired=paired(active,base)))
        write(result_path,dict(status="RUNNING",rows=rows))
        state("transfer_task",source=group,target=spec["target_variant"],n=len(rows),total=len(plan))
    totals={}
    for kind in ("noise","camera"):
        records=[r for r in rows if r["kind"]==kind]
        # Distinct source-to-target assignments are experimental pairs.
        def combined(side):
            return {"episodes":[dict(e,instance_id=r["source_group"]+"/"+e["instance_id"]) for r in records for e in r[side]["episodes"]]}
        if records:
            totals[kind]=paired(combined("adapted"),combined("base"))
    result=dict(status="FAIL" if errors else "PASS" if all(r["adapter_source"]=="v3 locked" for r in rows) else "WARN",rows=rows,errors=errors,totals=totals,
                distance_definition="yaw、pitch 用最短角差（度），dist 用 LIBERO 命名的百分数单位，三轴等权欧氏距离。并列比较腕部两角，再以固定哈希打破平局。",
                training_exclusion="排除该 adapter 救场流与全部历史干净锚样本涉及的基础任务。冻结基座预训练不属于本次适配训练。")
    write(result_path,result)
    return result

def sanity_plan():
    result=[]
    for kind in ("light","background"):
        opts=[r for r in _catalog() if r["perturbation_type"]==kind]
        pick=min(opts,key=lambda r:(r["difficulty_level"],rank("low-shift",r["variant_id"])))
        ids=init_ids(pick["task"],("low-shift",kind),35)
        result.append(dict(group="sanity_"+kind,variant_id=pick["variant_id"],difficulty=pick["difficulty_level"],
                           fold=dict(main=roster(pick,ids[:20],"sanity-holdout"),stream=roster(pick,ids[20:],"sanity-stream"))))
    return result

def run_sanity(model,state):
    from guard_adapt.v3.paired_eval import evaluate,summary
    from guard_adapt.v3.paired_v3 import run_low_shift
    folder=OUT/"sanity"
    plan=frozen(folder/"schedule.json",sanity_plan)
    recipe=json.loads((OUT/"part3_recipe_selection.json").read_bytes())["selected_recipe"]
    rows, errors=[], []
    target=OUT/"part6_sanity.json"
    for spec in plan:
        group=spec["group"]
        model.set_arm("Base")
        records=recover_cell(lambda:evaluate(model,folder/group/"Base",spec["fold"]["main"],state),state,group+"/Base",errors)
        stream=recover_cell(lambda:run_low_shift(model,state,group,spec["fold"],records,recipe=recipe),state,group+"/C",errors) if records else None
        if not stream:
            write(target,dict(status="RUNNING",rows=rows,errors=errors))
            continue
        rows.append(dict(group=group,variant_id=spec["variant_id"],published_difficulty=spec["difficulty"],base=summary(records),stream_result=stream))
        write(target,dict(status="RUNNING",rows=rows))
        state("sanity_task",group=group,n=len(rows),total=len(plan))
    result=dict(status="FAIL" if errors else "PASS" if all(r["stream_result"]["status"]=="PASS" for r in rows) else "WARN",rows=rows,errors=errors,
                note="选择最低发布难度的非封存偏移；按固定哈希选任务。n=20 的配对差不能证明统计等效。")
    write(target,result)
    return result
