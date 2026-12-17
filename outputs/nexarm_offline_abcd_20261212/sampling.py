"""Reconstruct supervised sampling only, without loading CUDA or any server model."""
import json, ast, hashlib, csv, pathlib
from typing import Any
import numpy as np
D=pathlib.Path(__file__).resolve().parent
spec=json.loads((D/'protocol.json').read_text())
code=D.parents[1]/'real_robot/serve_nexarm_pi05.py'
assert hashlib.sha256(code.read_bytes()).hexdigest()==spec['server']
HORIZON=20
func=next(x for x in ast.walk(ast.parse(code.read_text())) if isinstance(x,ast.FunctionDef) and x.name=='_collect_rescue_metadata')
exec(compile(ast.Module(body=[func],type_ignores=[]),str(code),'exec'))
runs=list(map(json.loads,(D/'timings.jsonl').read_text().splitlines()))
rank={}
for ep in spec['train']:
    for r in map(json.loads,(pathlib.Path(ep)/'trajectory.jsonl').read_text().splitlines()):
        if r.get('control_mode')=='human':rank[(ep,r['step'])]=len(rank)+1
def raw_id(sample):
    src,t=sample['key']
    if src not in spec['train']:src=json.loads((pathlib.Path(src)/'meta.json').read_text())['source']
    return rank[(src,t)]
lines=[]
for g in 'ABCD':
    prev=0; seen=set(); hist=[]
    for rec in [r for r in runs if r['group']==g]:
        n,folders=spec['menus'][g][rec['update']-1]
        data,_=_collect_rescue_metadata(None,folders,stride=2,min_chunk_len=5)
        assert len(data)==rec['num_rescue_samples']
        gen=np.random.default_rng(1234+rec['update']-1)
        idx=[]
        for t in range(rec['steps']):
            idx.extend(gen.choice(len(data),size=8,replace=False).tolist())
            gen.choice(100,size=4,replace=False)
        keys={data[i]['key'] for i in idx}
        assert len(keys-seen)==rec['cache_misses'] and len(keys&seen)==rec['cache_hits']
        seen.update(keys)
        starts=[raw_id(data[i]) for i in idx]
        assert max(starts)<=n
        fresh=sum(s>prev for s in starts)
        overlap=sum(s+data[i]['valid_len']-1>prev for s,i in zip(starts,idx))
        hist+=starts
        lines.append(dict(tag=rec['tag'],visible=n,new_raw_frames=n-prev,draws=len(idx),new_starts=fresh,any_new_label=overlap,unique_starts=len(set(starts)),starts_q1=sum(x<=742 for x in starts),starts_q4=sum(x>2225 for x in starts)))
        prev=n
    print(g,'N',len(hist),'quarters',np.histogram(hist,bins=[0,743,1485,2226,2968])[0],'fresh per update',[r['new_starts'] for r in lines if r['tag'][0]==g],'last',lines[-1])
with open(D/'sampling.csv','w',newline='') as o:
    w=csv.DictWriter(o,fieldnames=lines[0]);w.writeheader();w.writerows(lines)

