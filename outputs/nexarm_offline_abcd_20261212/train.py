"""Four offline schedules. Never opens a port, motor or camera. Run under GuardAdapt env.sh."""
import sys, time, gc, hashlib, json, os, struct
from pathlib import Path
import numpy as np
import torch
import cv2
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/"real_robot"))
import serve_nexarm_pi05 as srv
def dump(p,d):
    (out/p).write_text(json.dumps(d,ensure_ascii=False,indent=2))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dirs(kind):
    return sorted(p.parent for p in (root/"outputs"/("episodes_"+kind)).glob("*/meta.json") if json.loads(p.read_text()).get('human_steps',0)>0 and json.loads(p.read_text())['outcome']=='success')
train=dirs('shift_v2_pool_train')
test=dirs('shift_v2_adapt')+dirs('shift_v2_clutch_train')
assert len(train)==7 and len(test)==10
def rows(p):
    return list(map(json.loads,(p/"trajectory.jsonl").read_text().splitlines()))
h=[[r for r in rows(p) if r['control_mode']=='human'] for p in train]
n=sum(map(len,h))
assert n==2967
assert len({sha(p/'trajectory.jsonl') for p in train+test})==17
plans=dict(A=(50,1),B=(10,5),C=(6,8),D=(4,12))
def paths(num):
    # Expose only a chronological prefix. An incomplete human segment cannot supply labels beyond the cutoff.
    seen=[]
    for ep,seg in zip(train,h):
        if num<=0: break
        if num>=len(seg): seen.append(str(ep))
        else:
            p=out/'prefixes'/f"{ep.name}_h{num:04d}"
            p.mkdir(exist_ok=True,parents=True)
            if not (p/'frames').exists(): (p/'frames').symlink_to(ep/'frames',target_is_directory=True)
            (p/'meta.json').write_text(json.dumps({'prompt':srv.DEFAULT_PROMPT, 'source':str(ep),'visible_human_frames':num}))
            (p/'trajectory.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in seg[:num]))
            seen.append(str(p))
        num-=len(seg)
    return seen
menus={g:[(round(n*i/k),paths(round(n*i/k))) for i in range(1,k+1)] for g,(s,k) in plans.items()}
cfg=dict(sup_count=8,anchor_count=4,anchor_weight=2.0,micro=4,stride=2,lr=5e-5,trim_still=True,accumulate=False,reset_lora=False)
manifest=dict(train=list(map(str,train)),holdout=list(map(str,test)),trajectories={p.name:sha(p/'trajectory.jsonl') for p in train+test},plans=plans,cfg=cfg, menus=menus,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),server=sha(srv.__file__),base=srv.DEFAULT_CHECKPOINT,anchors=sha(Path(srv.DEFAULT_CAL_DIR)/'velanc_anchor_pool.pt'))
dump('protocol.json',manifest)
assert not (out/'timings.jsonl').exists()
e=srv.PolicyEngine(srv.DEFAULT_CHECKPOINT,srv.DEFAULT_PROMPT,'cuda',10,adapter_save_dir=str(out/'weights'))
q=rows(train[0])[0]
ims=[cv2.cvtColor(cv2.imread(str(train[0]/q[k+'_frame'])),cv2.COLOR_BGR2RGB) for k in ('front','wrist')]
header=json.dumps(dict(front_shape=ims[0].shape,wrist_shape=ims[1].shape,state=q['state'],use_monitor=False)).encode()
payload=struct.pack('>I',len(header))+header+b''.join(x.tobytes() for x in ims)
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()
for group in ['A','C','B','D']:
    steps,num=plans[group]
    e.set_adapter_mode(enabled=True, reset=True, seed=0,clear_rescue_dirs=True,merge_for_inference=True)
    assert e.update_count==0 and not e.rescue_cache
    gc.collect()
    torch.cuda.empty_cache()
    for i,(visible,rs) in enumerate(menus[group],start=1):
        tag=f"{group}{i:02d}"
        body=dict(cfg,steps=steps,save_tag=tag,rescue_dirs=rs)
        t0=sync()
        result=e.adapt_online(body)
        t1=sync()
        pred=e.infer_binary(payload)
        t2=sync()
        assert e.update_count==i and result["adapters_merged"] and result['trimmed_stats']['raw_human_frames']==visible
        assert np.isfinite(np.array(pred['actions'])).all()
        record=dict(group=group,update=i,visible=visible,tag=tag,wall_s=t1-t0,until_first_action_s=t2-t0,first_forward_s=t2-t1,weights_sha=sha(result['saved_path']),**result)
        with (out/'timings.jsonl').open('a') as o: print(json.dumps(record),file=o)
        print('DONE',tag,'visible',visible,'wall',round(t1-t0,3),'ready',round(t2-t0,3),flush=True)
    assert result['num_rescue_samples']==1337
(out/'training.ok').write_text('26 updates completed\n')
# One process for both phases. The evaluation script can also be run standalone.
if (out/'evaluate.py').exists():
    import evaluate
    evaluate.run(e)

