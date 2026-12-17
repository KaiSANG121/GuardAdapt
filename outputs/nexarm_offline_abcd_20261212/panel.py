"""CPU-only panel preparation. No connection to the policy server or robot."""
import cv2, numpy as np, pathlib, json, hashlib
import pyarrow.parquet as pq
cv2.setNumThreads(1)
D=pathlib.Path(__file__).resolve().parent
ROOT=D.parents[1]
spec=json.loads((D/'protocol.json').read_text())
images=[]; states=[]; labels=[]; info=[]
def add(domain,ep,t,front,wrist,state,target,context):
    images.append(np.stack([front,wrist]))
    states.append(np.array(state,np.float32))
    labels.append(np.array(target,np.float32))
    info.append(dict(domain=domain,ep=ep,t=int(t),context=context))
def episode(path,shift):
    rec=list(map(json.loads,(path/'trajectory.jsonl').read_text().splitlines()))
    assert hashlib.sha256((path/'trajectory.jsonl').read_bytes()).hexdigest()==spec['trajectories'].get(path.name,hashlib.sha256((path/'trajectory.jsonl').read_bytes()).hexdigest())
    if shift:
        rec=[r for r in rec if r.get('control_mode')=='human']
        while rec and rec[0].get('rate_clipped'):rec=rec[1:]
        ix=np.where(np.max(abs(np.diff(np.array([a['safe_act'] for a in rec]),axis=0)),axis=1)>=4)[0]
        rec=rec[max(0,int(ix[0])-2):int(ix[-1])+6]
        count=6
        ctx='clutch' if 'clutch' in path.name else 'early'
    else:
        count=2
        ctx='successful_base'
    assert len(rec)>count*20 and all(a['step']+1==b['step'] for a,b in zip(rec,rec[1:]))
    for i in range(count):
        t0=int((i+.5)*len(rec)/count)-10
        if not shift:t0=t0//10*10
        for t in [t0,t0+10]:
            r=rec[t]
            def im(k):
                return cv2.cvtColor(cv2.imread(str(path/r[k+'_frame'])),cv2.COLOR_BGR2RGB)
            target=[k['safe_act'] for k in rec[t:t+10]] if shift else np.full((10,6),np.nan)
            add('Shift' if shift else 'CleanReplay',path.name,r['step'],im('front'),im('wrist'),r['state'],target,ctx)
for s in spec['holdout']: episode(pathlib.Path(s),True)
clean=sorted(p.parent for p in (ROOT/'outputs/episodes_clean_base').glob('*/meta.json') if json.loads(p.read_text())['outcome']=='success')
assert len(clean)==8
for p in clean:episode(p,False)
ds=pathlib.Path.home()/'datasets/nexarm_drawer_50_v21'
for ep in range(50):
    name=f'episode_{ep:06d}'
    table=pq.read_table(ds/'data/chunk-000'/(name+'.parquet'),columns=['observation.state','action'])
    state=np.stack(table['observation.state'].to_pylist())
    act=np.stack(table['action'].to_pylist())
    N=len(state)
    anchors=[round(t*(N-1)) for t in [.25,.65]]
    start=int([.10,.39,.51,.79,.89][ep%5]*(N-1))
    assert all(start+19<u or u+19<start for u in anchors)
    ims={}
    for k in ['front','wrist']:
        cap=cv2.VideoCapture(str(ds/'videos/chunk-000'/('observation.images.'+k)/(name+'.mp4')))
        for j in range(start+11):
            assert cap.grab()
            if j in (start,start+10):
                ok,bgr=cap.retrieve()
                assert ok
                ims[k,j]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        cap.release()
    for t in (start,start+10):add('CleanDemo',name,t,ims['front',t],ims['wrist',t],state[t],act[t:t+10],str(anchors))
assert len(info)==252 and all(a['ep']==b['ep'] and b['t']==a['t']+10 for a,b in zip(info[::2],info[1::2]))
meta=np.stack(states); y=np.stack(labels)
assert np.isfinite(meta).all() and np.isfinite(y[:120]).all() and np.isfinite(y[152:]).all()
print('panel',len(info),'image shapes',set(x.shape for x in images),'targets',y.shape,flush=True)
np.save(D/'frames.npy',np.stack(images))
np.savez(D/'targets.npz',state=meta,labels=y)
(D/'panel.json').write_text(json.dumps(info,indent=2))

