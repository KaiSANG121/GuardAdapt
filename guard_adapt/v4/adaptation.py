"""Post-episode feedback, progress-certified segment selection and Arm C updates."""

from unittest.mock import patch

from guard_adapt.v3.monitor_v3 import OnlineACI


class Feedback(OnlineACI):
    def finish(self, called, success, reason=None, *, confirmed_false_alarm=None):
        if confirmed_false_alarm is not None and (type(confirmed_false_alarm) is not bool or not called):
            raise ValueError("A human release bit requires an observed alarm")
        if not called and not success:
            self.alpha += .015
            bit = None
        else:
            verified = called and (reason=="moving_agreement" if confirmed_false_alarm is None else confirmed_false_alarm)
            bit = self.observe(alarmed=called,autonomous_success=success and not called,
                               human_confirmed_false_alarm=verified,rescued=called and not verified)
        self.alpha = max(.05,min(.30,self.alpha))
        return bit


def admit(rec, human, streak, enabled):
    """Costs are finalized before admission. A fallback target ends within its selected segment."""
    if not rec["called"]:
        return [],streak,"no_call"
    if not human:
        raise ValueError("A billed takeover must supply its raw action frames")
    if not enabled and rec["late_fragment"]:
        return [],streak,"late_fragment"
    if not enabled or rec["release_reason"] in ("recovered","success") or rec["ema_delta"]>=.03:
        return human,0,"accepted"
    if streak<1:
        return [],streak+1,"no_progress"
    trace=rec["rescue_ema"]
    best = None
    low = trace[0]
    for point in trace[1:]:
        gain=point[1]-low[1]
        if best is None or gain>best[0]:
            best=(gain,low[0],point[0])
        if point[1]<low[1]:
            low=point
    if best is not None and best[0]>0:
        _,start,stop=best
    else:
        stop=len(human)
        start=max(0,stop-5)
    assert 0<=start<stop<=len(human)
    selected=[(human[i][0],human[i][1][:stop-i].copy()) for i in range(start,stop)]
    rec["fallback_interval"]=[start,stop]
    return selected,0,"cold_start_fallback"


def bill(ledger):
    for r in ledger:
        assert bool(r["human_steps"])==r["called"] and 0<=r["human_steps"]<=120
    return dict(calls=sum(r["called"] for r in ledger),human_steps=sum(r["human_steps"] for r in ledger),
                n_deploy=len(ledger),rejected_calls=sum(r.get("admission")=="no_progress" for r in ledger),
                fallbacks=sum(r.get("admission")=="cold_start_fallback" for r in ledger))


def train(model,human,success,anchors,scope,k,variant,micro):
    import torch
    from guard_adapt.v3 import train_v3
    opts=dict(arm="C",group=scope,k=k,recipe=1,method="VelAnc",replay_micro=micro)
    if variant=="original":
        return train_v3.train_update(model,human,success,anchors,[],**opts)
    assert variant in ("VS-1","VS-2")
    par=[p for layer in model.adapters.values() for p in (layer.a,layer.b)]
    previous=[p.detach().clone() for p in par] if variant=="VS-2" else []
    original=train_v3._train
    def configured(model,pools,counts,lr,decay,seed,steps,micro,checkpoint_layers):
        n_anchor=6 if k<=3 else 4
        remaining=16-n_anchor
        n_success=int(remaining/3+.5) if success else 0
        return original(model,pools,(remaining-n_success,n_success,0,n_anchor),1e-4,decay,seed,steps,micro,checkpoint_layers)
    with patch.object(train_v3,"_train",configured):
        result=train_v3.train_update(model,human,success,anchors,[],steps=24 if k<=3 else 40,**opts)
    expected_steps=24 if k<=3 else 40
    assert result["optimizer_steps"]==result["steps"]==expected_steps and result["lr"]==1e-4
    assert result["anchor_per_step"]==(6 if k<=3 else 4) and result["samples_per_step"]==16
    if previous:
        with torch.no_grad():
            for p,old in zip(par,previous,strict=True):
                p.lerp_(old,.25)
    return dict(result,vs_schedule=variant,adapter_parameter_retention=.25 if previous else 0.)
