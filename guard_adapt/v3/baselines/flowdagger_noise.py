"""Frozen pi05 with conditional noise prediction and ten-step Euler inversion."""
import hashlib
import time
import jax
import numpy as np
import torch
from torch import nn

from .phase2b_paths import OUT, write
from guard_adapt.v3 import seal_v3
from .timelydagger_pca import read
from .online import pv, run_stream, progress
from guard_adapt.v3.merged_lora import MergedPolicy
from libero_probe.policy_worker import masked_mean


class LatentHead(nn.Module):
    def __init__(self,visual):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(visual*2+8),nn.Linear(visual*2+8,256),nn.SiLU())
        self.residual=nn.Sequential(nn.Linear(256,256),nn.SiLU(),nn.Linear(256,256))
        self.output=nn.Linear(256,70)
    def forward(self,x):
        projected=self.project(x)
        return self.output(projected+self.residual(projected)).reshape(-1,10,7)


class FlowPolicy(MergedPolicy):
    def set_arm(self,arm,seed=0,**options):
        super().set_arm("Base")
        self.net.requires_grad_(False)
        assert not self.adapters and not any(p.requires_grad for p in self.net.parameters())
        self.head=None
        self.learned=False
        self.targets={}
        self.arm=arm
        if arm=="Flow":
            self.head_seed=seed

    def new_head(self,size):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.head_seed)
            self.head=LatentHead((size-8)//2).to(self.device)

    def features(self,shared):
        return torch.cat([shared.images[i].float().mean(1) for i in (0,1)]+[shared.state[:,:8].float()],-1)

    @torch.no_grad()
    def sample(self,observation,noise,*,bypass=None,monitor=True):
        shared=self.encode_frozen_vision(observation)
        lm=self.run_lm_from_vision(shared,tap=monitor)
        z=masked_mean(lm.hidden_states[15],shared.mask) if monitor else None
        x=noise
        if self.learned:
            x=noise.clone()
            x[:,:,:7]=self.head(self.features(shared))
        t=torch.ones(len(x),device=self.device)
        for _ in range(10):
            x=x-.1*self.net.denoise_step(shared.state,shared.mask,lm.past_key_values,x,t)
            t=t-.1
        return x,z

    def predict_base(self,obs,seed=None):
        flag=self.learned
        self.learned=False
        try:
            return super().predict_base(obs,seed)
        finally:
            self.learned=flag

    @torch.no_grad()
    def invert(self,pairs,verify=False):
        observations=[self.prepare(o) for o,_ in pairs]
        batch=jax.tree.map(lambda *v:torch.cat(v),*observations)
        shared=self.encode_frozen_vision(batch)
        lm=self.run_lm_from_vision(shared)
        prefix=(shared.state,shared.mask,lm.past_key_values)
        x=torch.cat([self.normalize(a) for _,a in pairs])
        mask=torch.arange(10,device=self.device)[None,:]<torch.tensor([len(a) for _,a in pairs],device=self.device)[:,None]
        t=torch.zeros(len(x),device=self.device)
        for _ in range(10):
            x=x+.1*self.net.denoise_step(*prefix,x,t)
            t=t+.1
        errors=[]
        if verify:
            y=x.clone()
            t=torch.ones(len(x),device=self.device)
            for _ in range(10):
                y=y-.1*self.net.denoise_step(*prefix,y,t)
                t=t-.1
            for raw,obs,(_,a) in zip(y,batch.state,pairs,strict=True):
                physical=self.native._output_transform(dict(state=obs.cpu().numpy(),actions=raw.cpu().numpy()))["actions"]
                errors.append(np.abs(physical[:len(a)]-a))
        return self.features(shared).cpu(),x[:,:,:7].contiguous().cpu(),mask.cpu(),errors

    def dataset(self,pairs):
        keys=[(id(o),id(a)) for o,a in pairs]
        missing=[i for i,key in enumerate(keys) if key not in self.targets]
        for start in range(0,len(missing),4):
            ids=missing[start:start+4]
            features,targets,mask,_=self.invert([pairs[i] for i in ids])
            for j,i in enumerate(ids):
                self.targets[keys[i]]=(features[j],targets[j],mask[j])
        return tuple(torch.stack(items).to(self.device) for items in zip(*(self.targets[key] for key in keys)))

    def fit(self,human,success,seed,*,lr=None,steps=None):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        partition=len(human)
        x,y,mask=self.dataset(human+success)
        if self.head is None:
            self.new_head(x.shape[-1])
        if steps is None:
            lr,steps=self.locked["lr"],self.locked["steps"]
        opt=torch.optim.AdamW(self.head.parameters(),lr=lr)
        gen=torch.Generator(device=self.device).manual_seed(seed)
        losses=[]
        for _ in range(steps):
            n=21 if success else 32
            indices=torch.randint(partition,(n,),generator=gen,device=self.device)
            if success:
                s=torch.randint(partition,len(x),(32-n,),generator=gen,device=self.device)
                indices=torch.cat((indices,s))
            pred=self.head(x[indices])
            valid=mask[indices]
            mse=((pred-y[indices]).square().mean(-1)*valid).sum()/valid.sum()
            loss=mse+.001*pred.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        self.learned=True
        assert not self.adapters and not any(p.requires_grad or p.grad is not None for p in self.net.parameters())
        assert torch.isfinite(torch.stack(losses)).all()
        torch.cuda.synchronize()
        return dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                    batch=32,steps=steps,lr=lr,prior=.001,last_loss=losses[-1].item())

    def digest(self):
        h=hashlib.sha256()
        for p in self.head.parameters():
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()


def verify_rescue_inversion(model,pools):
    # Use full-length chunks at distinct time offsets, from distinct deployments when possible.
    pairs,ids=[],[]
    eligible=[(r,h,[i for i,(_,a) in enumerate(h) if len(a)==10]) for r,h in pools]
    for pick in (0,-1):
        for rec,h,full in eligible:
            if not full or len(pairs)==8:
                continue
            i=full[pick]
            key=(rec["instance_id"],i)
            if key not in ids:
                pairs.append(h[i])
                ids.append(key)
    assert len(pairs)==8
    errors=[]
    roundtrip=[]
    for pair in pairs:
        obs,actions=pair
        state=model.prepare(obs).state[0].cpu().numpy()
        normalized=model.normalize(actions)[0].cpu().numpy()
        decoded=model.native._output_transform(dict(state=state,actions=normalized))["actions"]
        roundtrip.append(float(np.max(np.abs(decoded[:len(actions)]-actions))))
        errors.extend(model.invert([pair],True)[3])
    assert max(roundtrip)<1e-5, roundtrip
    maes=[float(e.mean()) for e in errors]
    mae=float(np.concatenate(errors).mean())
    check=dict(source="模拟救场代理（simulated rescue proxy）, camera_view311 Arm C clean-view oracle",
               instances_and_dense_offsets=ids,per_sample_physical_mae=maes,pooled_physical_mae=mae,
               normalization_roundtrip_max_abs=max(roundtrip),per_coordinate_mae=np.concatenate(errors).mean(0).tolist(),
               passed=bool(np.isfinite(mae) and mae<.05),frozen_parameters=sum(p.numel() for p in model.net.parameters()),
               trainable_backbone_parameters=0,dimensions=7,steps_each_direction=10,
               checkpoint="pi05_libero",dtype="native checkpoint")
    return check


def run_block(model):
    from .optional_flow import register
    register(model)
    original=type(model)
    model.__class__=FlowPolicy
    out=OUT/"b2_flowdagger.json"
    try:
        model.set_arm("Flow",617)
        folder,records=pv._prefix("camera_view311","C",5)
        pools=[]
        for rec in records:
            if rec["effective_update"]:
                h,s=pv._load_data(folder,rec)
                pools.append((rec,h))
        assert len(pools)==5
        check=verify_rescue_inversion(model,pools)
        mae=check["pooled_physical_mae"]
        result=read(out) if out.exists() else {}
        result.update(inversion=check,sealed_hits=seal_v3.install().sealed_hits)
        assert result["sealed_hits"]==0
        write(out,result)
        if not check["passed"]:
            result.update(status="FAILED_INVERSION",reason="10-step reverse/forward Euler reconstruction MAE exceeds 0.05")
            write(out,result)
            progress("b2_inversion_failed",mae=mae)
            return
        if "locked_configuration" not in result:
            train=[s for _,group in pools[:3] for s in group[::4]]
            val=[s for _,group in pools[3:] for s in group[::4]]
            assert train and val
            trials=[]
            for lr in (.0003,.001):
                for steps in (50,100):
                    model.head=None
                    fit=model.fit(train,[],713,lr=lr,steps=steps)
                    x,y,m=model.dataset(val)
                    with torch.no_grad():
                        validation=((model.head(x)-y).square().mean(-1)*m).sum().item()/m.sum().item()
                    trials.append(dict(lr=lr,steps=steps,validation_mse=validation,train=fit))
            best=min(trials,key=lambda v:v["validation_mse"])
            result.update(tuning=trials,tuning_source="camera_view311 archived training deployments 1–3 vs 4–5",
                          locked_configuration={k:best[k] for k in ("lr","steps")})
            write(out,result)
        model.locked=result["locked_configuration"]
        from .costs import measure_cells
        with measure_cells():
            for g in pv.GROUPS:
                run_stream(model,"b2",g,0)
    finally:
        model.set_arm("Base")
        model.__class__=original
