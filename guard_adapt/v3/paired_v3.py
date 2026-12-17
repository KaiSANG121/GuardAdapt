"""V3 paired training and evaluation. All history is accessed read-only after roster admission."""
from functools import lru_cache
from itertools import combinations
import gc
import gzip
import hashlib
import inspect
import importlib
import io
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from guard_adapt.clean_pools import clean_examples, sample_provenance
from guard_adapt.diag_rollout import deploy
from guard_adapt.pilot_data import atomic, ident, json_file, read, seed
from guard_adapt.v3.inventory_v3 import OUT, ROOT, bytes_used
from guard_adapt.v3.paired_eval import check, evaluate, ordered_history, paired, summary
from guard_adapt.v3 import train_v3

if 'replay_micro' not in inspect.signature(train_v3.train_update).parameters:
    importlib.reload(train_v3)
train_update=train_v3.train_update

DIAG = ROOT/'outputs/guard_adapt_diag'
DIAG_E = ROOT/'outputs/guard_adapt_diag_e'
GATE = ROOT/'outputs/guard_adapt_gate0'
GROUPS = ('camera_view311','camera_view158','noise40_moka','camera_view358')
METHODS = ('NoAnc','Weight-L2','CleanReplay-25%','CleanReplay-12.5%','VelAnc')
P3 = OUT/'part3_recipe_selection.json'
P4 = OUT/'part4_paired_matrix.json'
P5 = OUT/'part5_forgetting.json'


@lru_cache(maxsize=1)
def plans():
    path = DIAG_E/'schedules_e.json'
    entries = json.loads(path.read_bytes())
    expected = json.loads((DIAG_E/'schedule_audit.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['schedule_sha256']
    assert set(entries)==set(GROUPS)
    for fold in entries.values():
        assert len(fold['main']) == len(fold['clean']) == 20
        for cohort in fold.values():
            for row in cohort:
                check(row)
        assert not {ident(r) for r in fold['main']} & {ident(r) for r in fold['stream']}
    return entries


@lru_cache(maxsize=1)
def _anchors():
    src = json.loads((GATE/'pilot/clean_anchor_source.json').read_bytes())
    for row in src:
        check(row)
    p = read(GATE/'pilot/clean_anchor_pool.pkl.gz',True)
    assert src == p['source'] == sample_provenance(100)
    assert len(p['anchors']) == 100
    return p['anchors']


def pools(model, include_clean=False):
    anchors = _anchors()
    if not include_clean:
        return anchors, []
    source = sample_provenance(100)
    for r in source:
        check(r)
    clean = clean_examples(100)
    diff = []
    for obs,actions in clean:
        assert actions.shape == (10,7) and np.isfinite(actions).all()
        prepared = model.prepare(obs)
        raw = model.normalize(actions).detach().cpu().numpy()[0]
        assert np.all(raw[:,7:] == 0)
        decoded = model.native._output_transform({'state':prepared.state[0].cpu().numpy(),'actions':raw.copy()})['actions']
        diff.append(float(np.max(np.abs(decoded-actions))))
    max_error = max(diff)
    json_file(OUT/'part5_clean_replay_normalization.json', dict(status='PASS' if max_error<1e-5 else 'FAIL',
              examples=len(clean), scalar_coordinates=sum(len(a)*7 for _,a in clean), max_abs=max_error,
              source=source, source_field='A_exec physical LIBERO actions',
              check='100 full chunks -> normalize exactly once -> native checkpoint output transform, each with its own state'))
    assert max_error < 1e-5, ('clean replay normalization',max_error)
    return anchors, clean


def load_adapter(model, path, bypass=True):
    state = read(Path(path))
    assert state['arm'] in ('C','D','E') and state['layers']
    model.import_adapters(state)
    model.bypass = bypass


def _save_payload(path, obj, compressed=False):
    # Measure exact payload before the atomic temp write. Keep space for filesystem
    # blocks, per-episode JSON, public traces and the final audit/report.
    with io.BytesIO() as buf:
        if compressed:
            with gzip.GzipFile(fileobj=buf,mode='wb',compresslevel=1) as f:
                pickle.dump(obj,f,protocol=5)
        else:
            pickle.dump(obj,buf,protocol=5)
        needed=buf.tell()
        current=bytes_used()
        if current+needed+64_000_000>=5_000_000_000:
            raise RuntimeError(f'Binary payload would exceed disk budget with report reserve: {current}+{needed} bytes')
        with atomic(path,'wb') as f:
            f.write(buf.getbuffer())


def _deploy_with_retry(model, row, state):
    errors=[]
    for attempt in range(3):
        try:
            rec,h,s=deploy(model,row,noisy=False)
            rec['deployment_oom_retries']=errors
            return rec,h,s
        except torch.OutOfMemoryError as exc:
            errors.append(str(exc))
            if attempt==2:
                raise
        _emit(state,'deployment_oom_retry',instance_id=ident(row),attempt=attempt+1,error=errors[-1])
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(5*(attempt+1))


def _save_adapter(model, path):
    assert path.name in ('adapter-5.pkl','adapter-10.pkl')
    obj = model.export_adapters()
    assert all(t.device.type=='cpu' and t.dtype==torch.bfloat16 for pair in obj['layers'].values() for t in pair)
    _save_payload(path,obj)


def _weights_digest(model):
    digest=hashlib.sha256()
    for name,layer in sorted(model.adapters.items()):
        digest.update(name.encode())
        for parameter in (layer.a,layer.b):
            digest.update(parameter.detach().to('cpu').contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()



def _historical_folder(group,arm):
    if group=='camera_view358' or arm=='E':
        return DIAG_E/'cells'/group/arm
    if arm=='Base':
        return DIAG/'cells/base'/group
    return DIAG/'cells/0B'/group/arm


def _hist_eval_paths(group,arm,k):
    f = _historical_folder(group,arm)
    if group=='camera_view358' or arm=='E' or k==10:
        cell = DIAG_E/'cells'/group/arm/f'k{k}'/'cell.json'
        d = json.loads(cell.read_bytes())
        assert (d['group'],d['arm'],d['k'],d['sealed_hits'])==(group,arm,k,0)
        return Path(d['main_path']),Path(d['clean_path'])
    return (f/'main/eval.jsonl',(DIAG/'cells/base/clean' if arm=='Base' else f/'clean')/'eval.jsonl')


def _check_record(record, row):
    check(row)
    assert record['instance']==row and record['instance_id']==ident(row) and record['sealed_hits']==0
    assert record['called'] == (record['first_alarm'] is not None)
    assert record['human_steps']==record['raw_human_samples'] <= 120
    assert record['late_fragment'] == (record['called'] and 520-record['first_alarm'] < 25)
    assert record['human_samples'] == (0 if record['late_fragment'] else record['human_steps'])
    assert record['effective_update'] == bool(record['human_samples'])
    assert bool(record['success_samples']) == bool(record['success'] and not record['called'])


def _prefix(group,arm,k=5):
    folder = _historical_folder(group,arm)
    roster = plans()[group]['stream']
    for row in roster:
        check(row)
    stream = []
    with (folder/'stream.jsonl').open('r') as f:
        updates = 0
        for line in f:
            r = json.loads(line)
            _check_record(r,roster[len(stream)])
            assert r['effective_update'] == (r['update'] is not None)
            stream.append(r)
            updates += int(r['effective_update'])
            if updates == k:
                break
    assert updates == k
    return folder,stream


def _load_data(folder,r):
    if not r.get('data'):
        assert r['human_samples'] == r['success_samples'] == 0
        return [],[]
    name = r['data']
    assert Path(name).name == name and name.endswith('.pkl.gz')
    h,s = read(folder/name,True)
    assert (len(h),len(s)) == (r['human_samples'],r['success_samples'])
    return h,s


def _cell(group,arm,label,bypass,k,main,clean,stream,main_path,clean_path,adapter_path,source):
    fold = plans()[group]
    assert len(main)==len(clean)==20 and len(stream)<=len(fold['stream'])
    assert all(r['instance']==row for r,row in zip(main,fold['main'],strict=True))
    assert all(r['instance']==row for r,row in zip(clean,fold['clean'],strict=True))
    for i,r in enumerate(stream):
        _check_record(r,fold['stream'][i])
    u = [r['update'] for r in stream if r['effective_update']]
    assert len(u)==k and all(v['steps']==40 and v['samples_per_step']==16 for v in u)
    step_total = sum(r['human_steps'] for r in stream)
    return dict(group=group,arm=arm,label=label,bypass=bypass,k=k,status='PASS',source=source,
                main=summary(main),clean=summary(clean), main_path=str(main_path),clean_path=str(clean_path),
                adapter_path=str(adapter_path) if adapter_path else None,
                n_stream=len(stream),human_calls=sum(r['called'] for r in stream),human_steps=step_total,
                late_fragments=sum(r['late_fragment'] for r in stream),
                excluded_late_human_steps=sum(r['human_steps'] for r in stream if r['late_fragment']),
                effective_human_samples=sum(r['human_samples'] for r in stream),
                terminal_success_replay_samples=sum(r['success_samples'] for r in stream),
                update_seconds=[v['seconds'] for v in u], update_seconds_total=sum(v['seconds'] for v in u),
                update_details=u, stream_ledger=[{key:r[key] for key in ('instance_id','called','first_alarm',
                  'late_fragment','human_steps','human_samples','effective_update','success_samples','success')} for r in stream],sealed_hits=0, evaluation_weight_precision='live training-precision parameters; new archives BF16')


@lru_cache(maxsize=32)
def historical(group,arm,k):
    assert arm=='Base' and k==0 or k==5 and arm in ('C','D','E')
    fold=plans()[group]
    a,b = _hist_eval_paths(group,arm,k)
    folder,stream = (_historical_folder(group,arm),[]) if not k else _prefix(group,arm)
    main,clean = ordered_history(a,fold['main']),ordered_history(b,fold['clean'])
    return _cell(group,arm,{'Base':'Base','C':'C-on','D':'D-off','E':'E-on'}[arm],
                 arm in ('C','E'),k,main,clean,stream,a,b,folder/f'adapter-{k}.pkl' if k else None,'paired historical')


@lru_cache(maxsize=8)
def original_k10(group,arm):
    """Original constant-LR/4-anchor training, evaluated on the exact same pairs."""
    assert arm in ('C','E')
    cell_path=DIAG_E/'cells'/group/arm/'k10/cell.json'
    receipt=json.loads(cell_path.read_bytes())
    assert (receipt['group'],receipt['arm'],receipt['k'],receipt['sealed_hits'])==(group,arm,10,0)
    fold=plans()[group]
    n=receipt['stream_length']
    assert 10<=n<=len(fold['stream'])
    for row in fold['stream'][:n]:
        check(row)
    stream=[]
    for path in map(Path,receipt['streams']):
        assert path.name=='stream.jsonl' and path.is_relative_to(ROOT/'outputs')
        with path.open() as f:
            while len(stream)<n:
                line=f.readline()
                if not line:
                    break
                rec=json.loads(line)
                _check_record(rec,fold['stream'][len(stream)])
                stream.append(rec)
    assert len(stream)==n
    main_path,clean_path=_hist_eval_paths(group,arm,10)
    main=ordered_history(main_path,fold['main'])
    clean=ordered_history(clean_path,fold['clean'])
    label='C-original-k10' if arm=='C' else 'E-original'
    return with_base(_cell(group,arm,label,True,10,main,clean,stream,main_path,clean_path,
                          cell_path.parent.parent/'adapter-10.pkl','context only: historical original constant lr=2e-4, anchor=4/16'))


def with_base(cell):
    if cell['status'] != 'PASS':
        return cell
    base = historical(cell['group'],'Base',0)
    comparisons = {cohort:paired(cell[cohort],base[cohort]) for cohort in ('main','clean')}
    steps = cell['human_steps']
    return dict(cell, vs_base=comparisons, rohe_gain_per_human_step=comparisons['main']['delta_successes']/steps if steps else None)


def _immutable(path, obj):
    if path.exists():
        assert json.loads(path.read_bytes()) == obj, ('resume protocol drift',str(path))
    else:
        json_file(path,obj)


def _emit(state, event, **info):
    if state is not None:
        state(event, **info)


def _run(model,state,group,arm,label,bypass,targets,recipe,method,anchors,clean,*,history=False,remeasure5=False,low_fold=None,base_records=None):
    folder = OUT/'cells'/group/label
    fold = plans()[group] if low_fold is None else low_fold
    targets = sorted(targets)
    assert targets and set(targets)<={5,10} and (not history or targets[-1]>=5)
    spec = dict(group=group,arm=arm,label=label,bypass=bypass,targets=targets,recipe=recipe,method=method,
                history=history,remeasure5=remeasure5,schedule_sha256=hashlib.sha256(json.dumps(fold,sort_keys=True).encode()).hexdigest())
    _immutable(folder/'protocol.json',spec)
    def marker(k): return folder/f'k{k}'/'cell.json'
    def finished(): return all(marker(k).is_file() for k in targets)
    def result(): return [json.loads(marker(k).read_bytes()) for k in targets if marker(k).exists()]
    if finished():
        return result()
    model.set_arm(arm,seed=seed('diag-init',arm,group),bypass=bypass,monitor_stride=5)
    stream, human, success = [],[],[]
    k=0
    if history:
        source,stream = _prefix(group,arm)
        for r in stream:
            h,s=_load_data(source,r)
            human.extend(h); success.extend(s)
        k=5
        load_adapter(model,source/'adapter-5.pkl',bypass)
    offset=len(stream)
    def eval_target(exhausted=False):
        target = 5 if low_fold is not None else k
        if (k not in targets and not exhausted) or marker(target).exists():
            return
        if low_fold is not None:
            destination=folder/f'achieved-k{k}'
            records=evaluate(model,destination/'main',fold['main'],state)
            main,base=summary(records),summary(base_records)
            compared=paired(main,base)
            steps=sum(r['human_steps'] for r in stream)
            updates=[r['update'] for r in stream if r['effective_update']]
            cell=dict(status='PASS',group=group,arm=arm,label=label,k=k,stop_at_k=5,
                      stream_limit=len(fold['stream']),n_stream=len(stream),main=main,base=base,
                      vs_base={'main':compared},main_path=str(destination/'main'),
                      stop_reason='effective K=5' if k==5 else '15 distinct stream episodes',
                      human_steps=steps,human_calls=sum(r['called'] for r in stream),
                      update_details=updates,update_seconds_total=sum(u['seconds'] for u in updates),
                      effective_human_samples=sum(r['human_samples'] for r in stream),
                      excluded_late_human_steps=sum(r['human_steps'] for r in stream if r['late_fragment']),
                      rohe_gain_per_human_step=compared['delta_successes']/steps if steps else None,
                      stream_ledger=stream,adapter_path=str(folder/'adapter-5.pkl') if k==5 else None,sealed_hits=0)
        elif history and k==5 and not remeasure5:
            cell=with_base(dict(historical(group,arm,5),label=label))
        else:
            destination=folder/f'k{k}'
            main=evaluate(model,destination/'main',fold['main'],state)
            holdout=evaluate(model,destination/'clean',fold['clean'],state)
            adapter = (source if history and k==5 else folder)/f'adapter-{k}.pkl'
            cell=with_base(_cell(group,arm,label,bypass,k,main,holdout,stream,destination/'main',destination/'clean',
                                 adapter,'new autonomous evaluations'))
        json_file(marker(target),cell)
        _emit(state,'cell',group=group,arm=label,k=k,path=str(marker(target)))

    # Per-episode input and output records precede the next unit. Intermediate
    # parameters are reproduced from the committed dense inputs and fixed draw seeds.
    # Snapshot files with no episode commit are overwritten during replay.
    existing = []
    for idx in range(offset,len(fold['stream'])):
        path = folder/f'stream-{idx:03d}.json'
        if not path.is_file():
            break
        rec=json.loads(path.read_bytes())
        _check_record(rec,fold['stream'][idx])
        assert rec['effective_update']==(rec['update'] is not None)
        existing.append(rec)
    # Historical evaluations used their full-precision resident LoRA parameters.
    # Rebuild live weights from the same initialization rather than introducing
    # BF16 archive roundoff into the paired comparison after a restart.
    for rec in existing:
        h,s = _load_data(folder,rec)
        human.extend(h); success.extend(s)
        if rec['effective_update']:
            k+=1
            train_update(model,human,success,anchors,clean,arm=arm,group=group,k=k,method=method,recipe=recipe,
                         replay_micro=rec['update']['student_forward_batch'])
            assert _weights_digest(model)==rec['update']['resident_adapter_sha256'], ('replay differs',group,label,k)
        stream.append(rec)
    if k in targets:
        eval_target()
    for idx in range(len(stream),len(fold['stream'])):
        if k==targets[-1]: break
        row=fold['stream'][idx]
        check(row)
        pending=folder/f'deployed-{idx:03d}.json'
        if pending.is_file():
            rec=json.loads(pending.read_bytes())
            _check_record(rec,row)
            h,s=_load_data(folder,rec)
        else:
            rec,h,s=_deploy_with_retry(model,row,state)
            _check_record(rec,row)
            assert len(h)==rec['human_samples'] and len(s)==rec['success_samples']
            rec.update(data=None,update=None)
            if h or s:
                rec['data']=f'samples-{idx}.pkl.gz'
                _save_payload(folder/rec['data'],(h,s),True)
            json_file(pending,rec)
            _emit(state,'deployment_completed',group=group,arm=label,episode=idx+1,k=k)
        human.extend(h); success.extend(s)
        if rec['effective_update']:
            k+=1
            stats=train_update(model,human,success,anchors,clean,arm=arm,group=group,k=k,method=method,recipe=recipe)
            stats['resident_adapter_sha256']=_weights_digest(model)
            rec['update']=stats
            if k in (5,10):
                _save_adapter(model,folder/f'adapter-{k}.pkl')
        json_file(folder/f'stream-{idx:03d}.json',rec)
        stream.append(rec)
        _emit(state,'stream_committed',group=group,arm=label,episode=idx+1,k=k)
        eval_target()
    if k<targets[-1] and low_fold is not None:
        eval_target(exhausted=True)
    elif k<targets[-1]:
        for target in targets:
            if target>k:
                json_file(marker(target),dict(status='WARN',reason='distinct nonsealed stream exhausted',
                           group=group,arm=arm,label=label,k=target,actual_k=k,stream_length=len(stream),
                           human_calls=sum(r['called'] for r in stream), human_steps=sum(r['human_steps'] for r in stream),
                           excluded_late_human_steps=sum(r['human_steps'] for r in stream if r['late_fragment']),
                           update_seconds=[r['update']['seconds'] for r in stream if r['effective_update']] ))
    assert finished()
    # Evaluation receipts and complete rescue ledgers are durable. Full RGB crops
    # of this completed local cell are transient training inputs, all derived here.
    for i in range(offset,len(stream)):
        name=stream[i].get('data')
        if name:
            assert name==f'samples-{i}.pkl.gz'
            (folder/name).unlink(missing_ok=True)
    return result()


def run_low_shift(model,state,group,fold,base_records,recipe=1):
    assert len(fold['stream'])==15 and len(fold['main'])==len(base_records)==20
    assert not {ident(r) for r in fold['main']} & {ident(r) for r in fold['stream']}
    assert all(r['instance']==row for r,row in zip(base_records,fold['main'],strict=True))
    for row in fold['main']+fold['stream']:
        check(row)
    anchors,_=pools(model)
    return _run(model,state,group,'C','low-shift-C',True,[5],recipe or 1,'VelAnc',anchors,[],
                low_fold=fold,base_records=base_records)[0]


def _compared(rows):
    results=[]
    for a,b in combinations([r for r in rows if r['status']=='PASS'],2):
        if a['group']!=b['group'] or a['label']==b['label'] and a['k']==b['k']:
            continue
        results.append(dict(group=a['group'],a=a['label'],b=b['label'],k_a=a['k'],k_b=b['k'],
                            **{c:paired(a[c],b[c]) for c in ('main','clean')}))
    return results


def _run_safe(model,state,group,arm,label,bypass,targets,recipe,method,anchors,clean,**opts):
    try:
        return _run(model,state,group,arm,label,bypass,targets,recipe,method,anchors,clean,**opts)
    except torch.OutOfMemoryError as exc:
        msg=str(exc)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    _emit(state,'cell_oom',group=group,arm=label,error=msg)
    rows=[]
    for k in targets:
        path=OUT/'cells'/group/label/f'k{k}'/'cell.json'
        if path.exists():
            rows.append(json.loads(path.read_bytes()))
        else:
            rows.append(dict(status='FAIL',reason='OOM after available memory retries',error=msg,group=group,
                             arm=arm,label=label,k=k))
    return rows


def run_part3(model,state):
    anchors,_=pools(model)
    group='camera_view158'
    rows=[]
    for recipe in (1,2):
        rows+=_run_safe(model,state,group,'C',f'recipe-{recipe}',True,[10],recipe,'VelAnc',anchors,[],history=True)
    eligible=[r for r in rows if r['status']=='PASS' and r['clean']['sr']['fraction']>=.85]
    # Resolve an OOD tie by Clean retention, then the smaller anchor budget.
    winner=max(eligible,key=lambda r:(r['main']['sr']['numerator'],r['clean']['sr']['numerator'],r['label']=='recipe-1')) if eligible else None
    baseline=with_base(historical(group,'C',5))
    cells=[baseline,*rows]
    result=dict(status='PASS' if winner and all(r['status']=='PASS' for r in rows) else 'FAIL',
                selected_recipe=int(winner['label'][-1]) if winner else None,
                clean_sr_min=.85,selection_order=['highest OOD successes among Clean>=17/20',
                                                  'highest Clean successes','smaller anchor budget'],
                source_adapter=baseline['adapter_path'],cells=cells,paired_comparisons=_compared(cells))
    json_file(P3,result)
    _emit(state,'recipe_selection',selected=result['selected_recipe'],path=str(P3))
    return result


def _effects(rows):
    metrics={
        'ood_sr':lambda c:c['main']['sr']['fraction'],
        'fused_auroc':lambda c:c['main']['fused_auroc'],
        'probe_auroc':lambda c:c['main']['probe_auroc']}
    for cohort in ('main','clean'):
        for name in ('recall','h_fpr'):
            for mode in ('static','aci_0.01','aci_0.015'):
                metrics[f'{cohort}_{mode}_{name}']=lambda c,g=cohort,s=mode,n=name:c[g]['monitoring'][s][n]['fraction']
    grid={(c['arm'],c['bypass']):c for c in rows if c['status']=='PASS'}
    if len(grid)!=4:
        return {'status':'WARN','reason':'2x2 incomplete'}
    out={}
    for name,fn in metrics.items():
        c0,c1,d0,d1=(fn(grid[key]) for key in (('C',False),('C',True),('D',False),('D',True)))
        if any(v is None for v in (c0,c1,d0,d1)):
            out[name]=None
        else:
            out[name]=dict(bypass_on_minus_off=((c1-c0)+(d1-d0))/2,
                           location_c_minus_d=((c1-d1)+(c0-d0))/2, interaction=(c1-c0)-(d1-d0),
                           c_on_minus_off=c1-c0,d_on_minus_off=d1-d0)
    return out


def run_part4(model,state):
    selection=json.loads(P3.read_bytes())
    recipe=selection['selected_recipe']
    anchors,_=pools(model)
    cells=[]
    def tuned(g,a):
        label=f'{a}-tuned'
        if not recipe:
            if a=='E':
                initial=_run_safe(model,state,g,a,label,True,[5],1,'VelAnc',anchors,[],history=True,remeasure5=True)
            else:
                initial=[with_base(dict(historical(g,a,5),label=label))]
            return [*initial,dict(group=g,arm=a,label=label,k=10,status='WARN',reason='no qualifying recipe')]
        return _run_safe(model,state,g,a,label,True,[5,10],recipe,'VelAnc',anchors,[],history=True,remeasure5=a=='E')
    cells+=tuned('camera_view311','C')
    matrix={}
    for group in ('camera_view311','camera_view158'):
        rows=[with_base(historical(group,'C',5)),with_base(historical(group,'D',5))]
        for arm,bypass in (('C',False),('D',True)):
            rows+=_run_safe(model,state,group,arm,f'{arm}-'+('on' if bypass else 'off'),bypass,[5],1,'VelAnc',anchors,[])
        matrix[group]=dict(cells=rows,effects=_effects(rows),paired_comparisons=_compared(rows))
    for group in ('camera_view158','camera_view358'):
        cells+=tuned(group,'E')
        cells.append(with_base(dict(historical(group,'E',5),label='E-original')))
        cells.append(original_k10(group,'E'))
    # Complete the C curves and compare E to a C with exactly the selected late recipe.
    cells.append(with_base(dict(historical('camera_view158','C',5),label='C-tuned')))
    if recipe:
        c=next(r for r in selection['cells'] if r['label']==f'recipe-{recipe}')
        cells.append(dict(c,label='C-tuned'))
    else:
        cells.append(dict(group='camera_view158',arm='C',label='C-tuned',k=10,status='WARN',reason='no qualifying recipe'))
    for group in ('camera_view358','noise40_moka'):
        cells+=tuned(group,'C')
    if not recipe:
        cells.extend(original_k10(g,'C') for g in ('camera_view158','noise40_moka','camera_view358'))
    baselines=[with_base(historical(g,'Base',0)) for g in GROUPS]
    complete=all(r['status']=='PASS' for r in cells) and all(len(m['effects'])>2 for m in matrix.values())
    result=dict(status='PASS' if complete else 'WARN',selected_recipe=recipe,cells=[*baselines,*cells],factorial=matrix,
                paired_comparisons=_compared([*baselines,*cells]))
    json_file(P4,result)
    _emit(state,'paired_matrix_complete',path=str(P4))
    return result


def run_part5(model,state):
    recipe=json.loads(P3.read_bytes())['selected_recipe']
    p4=json.loads(P4.read_bytes())
    anchors,clean=pools(model,include_clean=True)
    cells=[]
    for group in ('camera_view311','noise40_moka'):
        targets=[5,10] if group=='noise40_moka' else [5]
        for method in METHODS:
            if method=='VelAnc':
                for k in targets:
                    src=next((c for c in p4['cells'] if c['group']==group and c['label']=='C-tuned' and c['k']==k),None)
                    if src is None and k==5:
                        src=with_base(historical(group,'C',5))
                    assert src is not None
                    cells.append(dict(src,label=method,method=method))
            else:
                controls=_run_safe(model,state,group,'C',method,True,targets,recipe or 1,method,anchors,clean)
                cells.extend(dict(c,recipe_invariant=True,
                    recipe_invariance='Both candidate recipes use lr=1e-4 after K5. This control has zero velocity anchors.') for c in controls)
    if not recipe:
        cells.append(original_k10('noise40_moka','C'))
    # Use the Part 3 Clean retention criterion across all three settings,
    # then compare pooled OOD successes at equal denominators.
    expected={('camera_view311',5),('noise40_moka',5),('noise40_moka',10)}
    summaries={}
    for method in ('CleanReplay-25%','CleanReplay-12.5%'):
        rows=[r for r in cells if r['label']==method and r['status']=='PASS']
        if {(r['group'],r['k']) for r in rows}==expected:
            summaries[method]=dict(settings_clean_ge_85=sum(r['clean']['sr']['fraction']>=.85 for r in rows),
                                   clean_successes=sum(r['clean']['sr']['numerator'] for r in rows),
                                   ood_successes=sum(r['main']['sr']['numerator'] for r in rows))
    winner=None
    if len(summaries)==2:
        winner=max(summaries,key=lambda m:(summaries[m]['settings_clean_ge_85'],summaries[m]['ood_successes'],
                                           summaries[m]['clean_successes'],m=='CleanReplay-12.5%'))
    complete=recipe is not None and all(r['status']=='PASS' for r in cells) and winner is not None
    result=dict(status='PASS' if complete else 'WARN',selected_recipe=recipe,cells=cells,clean_replay_comparison=summaries,
                best_clean_replay=winner,clean_replay_selection='Maximize number of settings with Clean >=85%, then pooled OOD successes, then pooled Clean successes, then prefer 12.5%.',
                paired_comparisons=_compared(cells),
                unmeasured_k10_reason='official VelAnc K10 lacks a qualifying recipe; zero-anchor comparators are recipe invariant' if not recipe else None)
    json_file(P5,result)
    _emit(state,'forgetting_comparison_complete',path=str(P5))
    return result
