"""Regression for the stand-alone OOD schedule. No serial, cameras or server."""
import tempfile, json, cv2
from pathlib import Path
import run,cabinet
def test():
    rows=run.plan()
    assert [r['point'] for r in rows]==['P08','P05','P01','P10','P03','P04','P09','P02','P07','P06']
    assert all(r['target_offset_mm'] is None and r['scene']=='OOD_1342' and r['stage']=='ood' for r in rows)
    im=cv2.imread(str(run.HERE/'ood_fixed_1342.jpg'))
    run.verify(run.HERE/'ood_fixed_1342.jpg',run.REF_SHA)
    assert all(r['reference_sha256']==run.REF_SHA for r in rows)
    assert cabinet.match(im)[0]==3
    assert cabinet.match(cv2.imread(str(run.HERE/'ood_now.jpg')))[0]<2
    assert not cabinet.cube(im,rows[0],rows)['ok']
    for fn in ('clean.jpg','candidate.jpg'):
        alt=run.HERE.parent/'nexarm_ood_A_20261214'/fn
        if alt.exists():
            assert cabinet.match(cv2.imread(str(alt)))[0]<2
    with tempfile.TemporaryDirectory() as d:
        out=Path(d)/'test'
        out.mkdir()
        s=run.Session(out,rows,1)
        a=run.launch_args(out,rows)
        assert a[a.index('--num-episodes')+1]=='10' and '--guardadapt' not in a
        h=dict(run.BASE_EXPECTED,update_count=1)
        assert not run.base(dict(h,adapter_enabled=True))
        assert not s.check_start(1,[2040]*6,im)
        for i,row in enumerate(rows,1):
            p=out/str(i)
            p.mkdir()
            s.observed={'ok':True}
            m=dict(**s.metadata(i,h),mode='LIVE',checkpoint=run.BASE,guardadapt=False,
                had_handoff=False,human_steps=0,steps_executed=1,adapter_enabled=False,episode_dir=str(p),
                fps=20,execute_steps=10,chunk_blend_steps=3,outcome='success' if i%2 else 'fail')
            run.write_json(p/'meta.json',m)
            (p/'trajectory.jsonl').write_text(json.dumps(dict(step=0,state=[2040]*6))+'\n')
            s.record(m)
            done,_=run.history(Path(d),rows)
            assert run.remaining(rows,done)==rows[i:]
        result=run.score(Path(d),rows,True)
        assert result['success']==5 and result['valid']==10 and not result['paired_clean']
    print('Offline mock only: PASS')
if __name__=='__main__':
    test()
