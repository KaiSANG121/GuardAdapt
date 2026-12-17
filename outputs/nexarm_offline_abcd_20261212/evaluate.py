"""Offline deterministic paired replay. Verify optimised path against the deployed sampler."""
from pathlib import Path
import hashlib, time, json, math, gc, sys
import cv2, torch, jax
import numpy as np
D=Path(__file__).resolve().parent
R=D.parents[1]
sys.path.insert(0,str(R/'real_robot'))
import serve_nexarm_pi05 as srv
TAGS=['Base','A01','C08','D12','B05','C01','D01','B01','C07','D11']
SEEDS=[121201,121202]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
@torch.no_grad()
def batch_cache(e,frames,states,b):
    chunks=[]
    for i in range(0,len(states),b):
        obs=[e.policy._input_transform({'observation/image':images[0].copy(),'observation/wrist_image':images[1].copy(),'observation/state':state.copy(),'prompt':e.default_prompt}) for images,state in zip(frames[i:i+b],states[i:i+b])]
        inp=jax.tree.map(lambda *v:torch.as_tensor(np.stack(v),device='cuda'),*obs)
        observation=srv.Observation.from_dict(inp)
        ims,ms,tok,tm,st=e.net._preprocess_observation(observation,train=False)
        vis=tuple(e.vision_tower(im).last_hidden_state for im in ims)
        lang=e.net.paligemma_with_expert.embed_language_tokens(tok)*math.sqrt(e.lm.config.hidden_size)
        mask=torch.cat([m[:,None].expand(*h.shape[:2]) for m,h in zip(ms,vis)]+[tm],dim=1)
        chunks.append((i,[x.cpu() for x in vis],lang.cpu(),mask,st,inp['state'].cpu().numpy(),observation if i==0 else None))
    return chunks
@torch.no_grad()
def predict(e,chunks,noises,check):
    answers=[]; errors=[]
    for i,vis,lang,mask,st,state,obs in chunks:
        n=len(st)
        x0=noises[:,i:i+n].to('cuda')
        if check and obs is not None:
            direct=e.net.sample_actions('cuda',obs,noise=x0[0].clone(),num_steps=10)
        e.lm.config._attn_implementation='eager'
        feats=torch.cat([e.projector(h.cuda()) for h in vis]+[lang.cuda()],dim=1)
        a=e.net._prepare_attention_masks_4d(srv.make_att_2d_masks(mask,torch.zeros_like(mask)))
        cache=e.lm(inputs_embeds=feats,attention_mask=a,position_ids=mask.cumsum(1)-1,
                   past_key_values=None,use_cache=True,adarms_cond=None,output_hidden_states=False).past_key_values
        ys=[]
        for z in x0:
            x=z.clone()
            dt=torch.tensor(-.1,device='cuda',dtype=torch.float32)
            t=torch.tensor(1.,device='cuda',dtype=torch.float32)
            for step in range(10):
                x=x+dt*e.net.denoise_step(st,mask,cache,x,t.expand(n))
                t=t+dt
            ys.append(x)
        if check and obs is not None:
            err=float((direct-ys[0]).abs().max())
            assert err<1.e-4,err
            errors.append(err)
        del cache
        seq=torch.stack(ys).float().cpu().numpy()
        actions=np.array([[e.policy._output_transform({'state':s.copy(),'actions':q.copy()})['actions'] for s,q in zip(state,z)] for z in seq])
        answers.append(actions)
    return np.concatenate(answers,axis=1),errors
def run(e):
    assert (D/'training.ok').exists()
    spec=json.loads((D/'protocol.json').read_text())
    assert sha(Path(srv.__file__))==spec['server']
    wts={r['tag']:r for r in map(json.loads,(D/'timings.jsonl').read_text().splitlines())}
    assert len(wts)==26
    lab=np.load(D/'targets.npz')
    frames=np.load(D/'frames.npy',mmap_mode='r')
    noise=torch.stack([torch.randn((len(frames),20,32),generator=torch.Generator().manual_seed(z)) for z in SEEDS])
    gc.collect();torch.cuda.empty_cache()
    e.set_adapter_mode(enabled=False,reset=True,clear_rescue_dirs=True)
    stamp('cache start',len(frames))
    chunks=batch_cache(e,frames,lab['state'],12)
    stamp('cached frozen vision',len(chunks))
    details={}
    for tag in TAGS:
        if tag!='Base':
            p=D/'weights'/(tag+'.pt')
            assert sha(p)==wts[tag]['weights_sha']
            e.set_adapter_mode(enabled=True,load_path=str(p),merge_for_inference=True)
            assert e._weight_mode=='merged' and e.update_count==int(tag[1:])
        assert (tag!='Base') == e.adapter_enabled
        start=time.perf_counter()
        pred,errors=predict(e,chunks,noise,True)
        assert pred.shape==(2,252,20,6) and np.isfinite(pred).all()
        np.save(D/(tag+'.npy'),pred.astype(np.float32))
        err=abs(pred[:,:,:10]-lab['labels'][None])
        details[tag]=dict(seconds=time.perf_counter()-start,max_diff_vs_native=errors,shift_arm=float(err[:,:120,:,:5].mean()),clean_arm=float(err[:,152:,:,:5].mean()),sha256=sha(D/(tag+'.npy')))
        stamp(tag,details[tag])
        (D/'eval_summary.json').write_text(json.dumps(dict(seeds=SEEDS,batch=12,tags=details),indent=2))
    (D/'eval.ok').write_text('paired replay OK')
if __name__=='__main__':
    e=srv.PolicyEngine(srv.DEFAULT_CHECKPOINT,srv.DEFAULT_PROMPT,'cuda',10,adapter_save_dir=str(D/'weights'))
    run(e)

