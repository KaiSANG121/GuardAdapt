"""Offline replay of start checks. No hardware connection or changes to scores."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib,io
import cv2
import numpy as np
import base as b
import cabinet as c

def check_light():
    """Replay changing daylight at P10 through both user-facing checks."""
    root=b.ROOT/"outputs/p10_light_20261215"
    p10=next(r for r in b.plan() if r["point"]=="P10")
    distances=[]
    scores=[]
    extra=[]
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        session=b.Session(Path(tmp),[p10])
        for batch in ["observations","verification","later","more","extra"]:
            files=sorted((root/batch).glob("s_*.png"))
            assert len(files)==36,batch
            for f in files:
                im=cv2.imread(str(f))
                original=im.copy()
                with patch.object(c,"capture",return_value=im):
                    raw,view=b.photo("pairs")
                assert session.check_start(1,[0,0,0,0,2000,0],im),f
                assert raw is im and np.array_equal(im,original)
                assert session.view==view and view["matrix"] is not None
                assert all(max(abs(x),abs(y))<=3 for _,x,y in view["patches"]+view["aligned_ood"])
                assert session.observed["nearest"]=="P10" and session.observed["distance_px"]<=10
                distances.append(session.observed["distance_px"])
                score=view["patches"][0][0]
                scores.append(score)
                if score<.80:
                    assert score>=.70 and all(s>=.80 for s,_,_ in view["patches"][1:])
                    assert all(s>=.75 and max(abs(x),abs(y))<=2 for s,x,y in view["aligned_landmarks"])
                    detail=view["top_check"]
                    assert detail["ok"] and min(*detail["contours"],detail["front"][0])>=.85
                    extra.append(detail)
        assert extra and len(extra)<len(scores)
    print("PASS P10 photo + start",len(distances),"distance px",min(distances),max(distances),
          "top score",min(scores),max(scores),"additional checks",len(extra))
    im=cv2.imread(str(root/"verification/s_2_11.png"))
    assert c.inspect_view(im)["top_check"]["ok"]
    # Perturb the second region alone. Its original 0.80 cutoff must still hold.
    for sigma,expected in ((12,True),(16,False)):
        noisy=im.copy()
        noise=np.random.default_rng(7).normal(0,sigma,(64,70,1))
        noisy[165:229,459:529]=np.clip(im[165:229,459:529]+noise,0,255)
        view=c.inspect_view(noisy)
        score=view["patches"][1][0]
        assert score<.85 and (score>=.80)==expected and view["ok"]==expected,view
        print("PASS simulated right side noise",score,"accepted",expected)
    for case in ("cover_top","cover_front","left","right","cover_landmark"):
        bad=im.copy()
        if case=="cover_top":bad[100:165,348:424]=0
        if case=="cover_front":bad[197:215,422:437]=0
        if case=="cover_landmark":bad[200:350,523:640]=0
        if case in ("left","right"):
            bad[75:304,322:549]=np.roll(bad[75:304,322:549],8 if case=="right" else -8,axis=1)
        result=c.inspect_view(bad)
        assert not result["ok"] and result["matrix"] is None,(case,result)
        if case=="right":assert result["raw_votes"]>=2
        if case=="cover_front":assert not result["top_check"]["ok"]
        print("PASS reject",case,result["reason"])
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        session=b.Session(Path(tmp),[b.plan()[0]])
        assert not session.check_start(1,[0,0,0,0,2000,0],im)
        assert session.view["ok"] and session.observed["nearest"]=="P10"
    print("PASS reject P10 when a different point is scheduled")

def check():
    p10=next(r for r in b.plan() if r["point"]=="P10")
    files=sorted(((b.ROOT/'outputs/ood_pairs_ShortB2_04_1342_20261215')/'session_20261215_141900_076806').glob('check_P10_*.jpg'))
    assert len(files)==67
    distances=[]
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        session=b.Session(Path(tmp),[p10])
        for f in files:
            im=cv2.imread(str(f))
            original=im.copy()
            assert session.check_start(1,[0,0,0,0,2000,0],im), f
            assert np.array_equal(im,original)
            assert session.observed['nearest']=='P10' and session.observed["distance_px"]<=10
            assert all(s>=.75 and max(abs(x),abs(y))<=2 for s,x,y in session.view['aligned_landmarks'])
            assert all(s>=.8 and max(abs(x),abs(y))<=3 for s,x,y in session.view['patches'])
            distances.append(session.observed["distance_px"])
    print('PASS P10 starts',len(distances),'first/last/min/max px',distances[0],distances[-1],min(distances),max(distances))
    assert not c.cube(im,b.plan()[0],b.plan(),view=session.view)['ok']
    print('PASS reject wrong point')
    for case in ['landmark','cabinet','shifted','rotation','blank']:
        bad=im.copy()
        if case=='landmark':bad[200:350,523:640]=0
        if case=='cabinet':bad[75:310,320:547]=0
        if case=='shifted':bad[75:310,320:547]=np.roll(bad[75:310,320:547],-12,axis=1)
        if case=='rotation':bad=cv2.warpAffine(im,cv2.getRotationMatrix2D((320,240),6,1),(640,480))
        if case=='blank':bad[:]=0
        result=c.inspect_view(bad)
        assert not result['ok'] and result['matrix'] is None,(case,result)
        print('PASS reject',case,result['reason'])
    first=sorted((b.ROOT/'outputs/ood_pairs_ShortB2_04_1342_20261215').glob('session_*/trial_0[1-4]*/frames/front_00000.jpg'))
    for f in first:
        r=next(r for r in b.plan() if r["point"]==f.parents[1].name.split('_')[2])
        obs=cv2.imread(str(f))
        view=c.inspect_view(obs)
        assert view['ok'] and c.cube(obs,r,b.plan(),view=view)['ok']
    print('PASS prior start frames',len(first))

if __name__=='__main__':
    check()
    check_light()
