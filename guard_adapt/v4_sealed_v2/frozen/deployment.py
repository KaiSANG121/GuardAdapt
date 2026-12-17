"""One guarded deployment, one possible takeover, and explicit release measurements."""
import numpy as np

from guard_adapt.v3.baselines.timelydagger_pca import Bridge
from guard_adapt.v3.phase3_fair import timelydagger_fair as fair
from .monitor import MODELS, PublicChannels, raw, inner, cdf


def deploy(model,row,policy,rule,tau,cfg,bridge,shadow=False):
    from guard_adapt import env_loader
    from guard_adapt.interventions import _examples
    from guard_adapt.pilot_data import ident
    from guard_adapt.screen_shifts_and_probe import HORIZON,probe_progress,stable_seed
    from guard_adapt.v3.paired_eval import check
    check(row)
    monitor=PublicChannels(cfg["window"])
    scorer=Bridge(bridge.mean,bridge.basis)
    from .eguard import EGuard, NAMES
    eguard = EGuard(cfg, policy) if policy in (*NAMES, "dd_only") else None
    if policy in ("NG1", "NG2"):
        from .ng_eguard import NGGuard
        eguard = NGGuard(cfg)
    t=0
    human_frames,human_actions,auto_frames,auto_actions=[],[],[],[]
    trace=[]
    previous=first=takeover=reason=before=None
    active=late=success=False
    with env_loader.VisualEnv(row,paired=True) as env:
        obs=env.reset()
        while t<HORIZON:
            actions,z=model.predict(obs,stable_seed("policy",row["seed"],t))
            features=monitor.step(t,probe_progress(z),obs["observation/state"])
            ema,dd,ratio,flat=features
            if eguard is not None:
                error = None if policy == "dd_only" else scorer.step(z)[1]
                score = eguard.step(t, ema, dd, ratio, error)
            elif policy == "Elapsed":
                score = t
            else:
                score=max(cdf(dd,cfg["dd"]),cdf(ratio,cfg["ratio"]))
            if policy in MODELS or policy=="Timely":
                _,error=scorer.step(z)
                if policy=="Timely":
                    score=error
                elif t>= (25 if policy=="M2" else max(25,cfg["window"])):
                    x=raw(np.array([t]),np.array([features]),cfg)
                    e=inner(x,np.array([error]),cfg,policy)[0]
                    score=max(score,cdf(e,cfg[policy]["early_peaks"]))
            if takeover is not None and (active or not trace or trace[-1][0]<len(human_actions)):
                trace.append((len(human_actions),float(ema)))
            if active and rule=="dynamic" and len(human_actions)>=20 and ema>before+.08:
                active=False
                reason="recovered"
            if takeover is None and score>tau:
                takeover=t
                first=dict(t=t,score=float(score),stall_fraction=float(sum(monitor.base.coupled))/12.,
                           proposed=actions[:5].copy(),previous=previous)
                if not shadow:
                    before=monitor.base.stats.peak
                    trace=[(0,float(ema))]
                    late=HORIZON-t<25
                    active=True
                    auto_frames.clear()
                    auto_actions.clear()
            if active:
                limit=60 if rule=="fixed60" else 120
                for i in range(min(5,HORIZON-t,limit-len(human_actions))):
                    paired,clean=env.paired_observations()
                    if i==0:
                        oracle,_=model.predict_base(clean,stable_seed("oracle",row["seed"],t))
                        if "expert" not in first:
                            first["expert"]=oracle[:5].copy()
                    action=oracle[i]
                    human_frames.append((len(human_actions),paired))
                    obs,success=env.step(action)
                    human_actions.append(action.copy())
                    t+=1
                    if success:
                        break
                if success or t==HORIZON:
                    _,last_z=model.predict(obs,stable_seed("policy",row["seed"],t))
                    end=.3*probe_progress(last_z)+.7*ema
                    trace.append((len(human_actions),float(end)))
                    reason="success" if success else "horizon"
                    active=False
                elif len(human_actions)==limit:
                    reason="fixed60" if rule=="fixed60" else "budget"
                    active=False
            else:
                chosen=actions[:min(5,HORIZON-t)]
                collect=takeover is None and not shadow
                if collect:
                    auto_frames.append((t,obs))
                obs,success,n=env.step_chunk(chosen)
                if collect:
                    auto_actions.extend(chosen[:n].copy())
                t+=n
            previous=actions[:5].copy()
            if success:
                break
    if shadow:
        return dict(instance=row,success=bool(success),steps=t,first_alarm=takeover)
    called=takeover is not None
    autonomous=bool(success and not called)
    h=_examples(human_frames,human_actions)
    s=_examples(auto_frames,auto_actions) if autonomous else []
    assert not called or trace[0][0]==0 and trace[-1][0]==len(human_actions)
    rec=dict(instance=row,instance_id=ident(row),success=bool(success),called=called,human_steps=len(human_actions),
             first_alarm=takeover,release_reason=reason,late_fragment=late,rescue_ema=trace,
             ema_delta=trace[-1][1]-trace[0][1] if called else None,steps=t,
             autonomous_success=autonomous,sealed_hits=0)
    bit,why,evidence=fair.feedback(rec,first or {},fair.rules(.01))
    if called:
        n=min(5,len(human_actions))
        rec["initial_action_pair"]={key:first[key][:n].tolist() if first[key] is not None else None
                                    for key in ("proposed","expert","previous")}
    rec.update(timing_feedback=bit,timing_reason=why,timing_evidence=evidence)
    return rec,h,s
