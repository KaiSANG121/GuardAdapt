"""Paired, episode-level offline analyses. Requires Python 3 and numpy only."""
import numpy as np, json, csv, sys, hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
def write(fname,rows):
    if not rows: return
    with open(D/fname,'w',newline='') as o:
        writer=csv.DictWriter(o,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
runs=[json.loads(z) for z in (D/'timings.jsonl').read_text().splitlines()]
assert len(runs)==26
metrics=[]
for g in 'ABCD':
    r=[v for v in runs if v['group']==g]
    assert r[-1]['visible']==2967 and r[-1]['num_rescue_samples']==1337
    v=np.array([z['until_first_action_s'] for z in r])
    w=np.array([z['wall_s'] for z in r])
    metrics.append(dict(group=g,steps=r[0]['steps'],count=len(r),total_steps=sum(z['steps'] for z in r),
        wall_mean=w.mean(),through_first_mean=v.mean(),through_first_median=np.median(v),p95=np.quantile(v,.95),
        fastest=v.min(),slowest=v.max(),under20=int((v<=20).sum()),total_wall=w.sum(),total_first=v.sum(),
        max_peak_GiB=max(z['peak_alloc_gib'] for z in r),mean_scan=np.mean([z['meta_scan_s'] for z in r]),
        mean_cache=np.mean([z['cache_fill_s'] for z in r]),mean_train=np.mean([z['train_s'] for z in r]),
        extra_wall=np.mean([z['wall_s']-z['total_s'] for z in r])))
write('latency.csv',metrics)
write('updates.csv',[{k:z[k] for k in ('tag','visible','num_rescue_samples','steps','meta_scan_s','cache_fill_s','train_s','total_s','wall_s','first_forward_s','until_first_action_s','peak_alloc_gib','loss_first_5','loss_last_5','weights_sha')} for z in runs])
meta=json.loads((D/'panel.json').read_text())
truth=np.load(D/'targets.npz')['labels'][None,...]
base=np.load(D/'Base.npy').astype(float)
assert base.shape==(2,252,20,6)
defs=json.loads((D/'eval_summary.json').read_text())['tags']
def aabs(a):
    return np.abs(a).mean(axis=tuple(range(2,a.ndim)))
def paired(x):
    return x.reshape(x.shape[0],-1,2).mean(axis=2)
def delta(a,n):
    return np.diff(a,n=n,axis=2)
def pack(p):
    # axes: two noises, frames, prediction horizon, joints
    act=p[:,:,:10,:]
    arm=act[:,:,:,:5]
    boundary=arm[:,1::2,0]-arm[:,0::2,9]
    # First step of deployed 3-step blend, ignoring hardware clipping.
    blended=.75*p[:,0::2,10,:5]+.25*arm[:,1::2,0]-arm[:,0::2,9]
    inter=arm[:,1::2]-p[:,::2,10:,:5]
    tr=truth
    out=dict(arm_mae=paired(aabs(arm-tr[:,:,:,:5])),grip_mae=paired(aabs(act[:,:,:,5:]-tr[:,:,:,5:])),
        mae6=paired(aabs(act-tr)),arm_vs_base=paired(aabs(arm-base[:,:,:10,:5])),grip_vs_base=paired(aabs(act[:,:,:,5:]-base[:,:,:10,5:])),
        first_diff=paired(aabs(delta(arm,1))),second_diff=paired(aabs(delta(arm,2))),jerk3=paired(aabs(delta(arm,3))),
        inter_sample_std=paired(aabs(np.broadcast_to(arm.std(0,keepdims=True),arm.shape))),
        jump=aabs(boundary),jump_blend3=aabs(blended),replan=aabs(inter),
        noise_gap=paired(aabs(arm-arm[::-1])))
    return out
pairs=meta[::2]
assert all(a['ep']==b['ep'] and b['t']==a['t']+10 for a,b in zip(pairs,meta[1::2]))
masks={d:np.array([x['domain']==d for x in pairs]) for d in ('Shift','CleanDemo','CleanReplay')}
masks.update({j:np.array([x['context']==j for x in pairs]) for j in ('early','clutch')})
results={}
for tag in defs:
    path=D/(tag+'.npy')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==defs[tag]['sha256']
    val=np.load(path).astype(float)
    assert np.isfinite(val).all() and val.shape==base.shape
    results[tag]=pack(val)
# Expert dynamics for scale only. 10-step labels are available for the observed segments.
expert=np.repeat(np.concatenate([truth,truth],axis=2),2,axis=0)
expmetrics=pack(expert)
eps=[]; table=[]; intervals=[]; trace=[]; bynoise=[]
def agg(m,mask):
    order=list(dict.fromkeys(x['ep'] for i,x in enumerate(pairs) if mask[i]))
    grouped=[]
    for ep in order:
        indices=[i for i,x in enumerate(pairs) if mask[i] and x['ep']==ep]
        grouped.append({k:float(x[:,indices].mean()) for k,x in m.items() if np.isfinite(x[:,indices]).all()})
    return order,grouped
for tag,m in results.items():
    for domain,mask in masks.items():
        order,rows=agg(m,mask)
        if domain in ('Shift','CleanDemo','CleanReplay'):
            eps.extend([dict(tag=tag,domain=domain,episode=ep,**{k:r.get(k,'') for k in m}) for ep,r in zip(order,rows)])
        avg={k:np.mean([r[k] for r in rows]) for k in rows[0]}
        table.append(dict(tag=tag,domain=domain,episodes=len(order),**{k:avg.get(k,'') for k in m}))
        if domain in ('Shift','CleanDemo'):
            for j in range(2):
                bynoise.append(dict(tag=tag,domain=domain,noise=j,arm_mae=m['arm_mae'][j,mask].mean(),grip_mae=m['grip_mae'][j,mask].mean(),jerk3=m['jerk3'][j,mask].mean()))
for domain in ('Shift','CleanDemo'):
    m=expmetrics
    trace.append(dict(domain=domain,**{k:v[:,masks[domain]].mean() for k,v in m.items() if k in ('first_diff','second_diff','jerk3','jump')}))
comparisons=[(z,'Base') for z in defs if z!='Base']+[
    ('C08','C07'),('D12','D11'),('C08','D12'),('C08','A01'),('D12','A01'),('B05','A01')]
for domain,mask in masks.items():
    rng=np.random.default_rng(20261212)
    order,rows=agg(results['Base'],mask)
    indices=rng.integers(len(order),size=(20000,len(order)))
    for tag,ref in comparisons:
        if tag not in results or ref not in results: continue
        _,r=agg(results[tag],mask)
        _,b=agg(results[ref],mask)
        for metric in r[0]:
            a=np.array([x[metric]-y[metric] for x,y in zip(r,b)])
            lo,hi=np.quantile(a[indices].mean(1),[.025,.975])
            intervals.append(dict(domain=domain,metric=metric,tag=tag,ref=ref,n=len(a),delta=a.mean(),ci_low=lo,ci_high=hi,lower=int((a<-1e-7).sum()),higher=int((a>1e-7).sum())))
write('metrics.csv',table);write('episodes.csv',eps);write('paired.csv',intervals);write('expert_motion.csv',trace);write('noise.csv',bynoise)
for r in table:
    if r['domain'] not in masks or r['domain'] in ('early','clutch'):continue
    print(r['tag'],r['domain'],*(round(r[k],3) if r[k]!='' else '-' for k in ('arm_mae','grip_mae','jerk3','jump','jump_blend3','arm_vs_base')))

