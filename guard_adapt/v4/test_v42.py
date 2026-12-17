from unittest.mock import patch
import numpy as np
from .adaptation_v42 import FeedbackV42, admit_v42
from .ng_eguard import NGGuard, early, match_quantiles, scores
from .runtime import configure


def test_failure_feedback_and_bounds():
    configure()
    ctrl=FeedbackV42(list(range(69)),.15,.015)
    start=ctrl.threshold()
    assert ctrl.finish(True,False,"moving_agreement") is None and ctrl.alpha==.175
    ctrl.finish(False,False)
    assert ctrl.threshold()<start
    assert ctrl.finish(True,True,"moving_agreement")==1
    assert ctrl.finish(True,True,"inconclusive") is None
    assert ctrl.finish(False,True)==0
    for _ in range(80):
        ctrl.finish(True,False)
    assert ctrl.alpha==.35
    for _ in range(80):
        ctrl.finish(True,True,"moving_agreement")
    assert ctrl.alpha==.05


def test_admission_counts_and_cold_start():
    configure()
    data=[(i,np.zeros((min(10,30-i),7))) for i in range(30)]
    rec=dict(called=True, release_reason="budget", late_fragment=False, ema_delta=.01,
             rescue_ema=[(0,.4),(10,.31),(20,.34),(30,.3)])
    for streak in (0,1):
        assert admit_v42(rec,data,streak,0)==([],streak+1,"no_progress")
    kept,streak,label=admit_v42(rec,data,2,0)
    assert (label,streak)==("cold_start_fallback",0) and rec["fallback_interval"]==[10,20]
    assert len(kept)==10 and len(kept[-1][1])==1
    assert admit_v42(rec,data,8,1)==([],9,"no_progress")
    for trace in ([(0,.4),(30,.4)], [(0,.4),(5,.43),(30,.40)]):
        assert admit_v42(dict(rec,rescue_ema=trace),data,2,0)[2]=="no_progress"
    assert admit_v42(dict(rec,late_fragment=True,release_reason="recovered"),data,0,1)[2]=="no_progress"
    assert admit_v42(dict(rec,late_fragment=True,release_reason="success"),data,0,1)[2]=="accepted"


def test_net_gain_causality_and_quantile_mapping():
    configure()
    t=np.arange(0,105,5)
    params=dict(lam=1.,rho=.25,t0=50)
    p=np.full(t.size,.4)
    p[:3]=[.47,.40,.43]
    ranks=np.linspace(.1,.9,t.size)
    curve=np.linspace(0,.3,t.size)
    raw=early(t,p,ranks,curve,params)
    np.testing.assert_allclose(raw,early(t,p+.31,ranks,curve,params),atol=1e-14)
    assert np.all(raw[t<50]==0)
    for n in range(1,len(t)):
        assert np.array_equal(raw[:n],early(t[:n],p[:n],ranks[:n],curve,params))
    cfg=dict(params=params,gain_q=curve,dd=[0,.1,.5],ratio=[0,.1,.3],error=[0,.2,.5,.9],
             dd_peaks=[.42,.7,.95],early_peaks=[0,.1,.2])
    f=np.array([p,np.linspace(0,1,t.size),np.zeros(t.size)]).T
    batch=scores(dict(t=t,features=f),ranks,cfg)
    tracker=NGGuard(cfg)
    np.testing.assert_array_equal(batch,[tracker.step(int(k),*v,e) for k,v,e in zip(t,f,ranks)])
    assert batch[-1]==1.0
    assert np.isclose(match_quantiles(.1,cfg["early_peaks"],cfg["dd_peaks"]),.7)
