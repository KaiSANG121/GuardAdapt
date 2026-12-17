from pathlib import Path
from unittest.mock import patch
import sys
import cv2
import numpy as np
import json
here=Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import cabinet as c,base
cv2.setNumThreads(1)
root=here.parent/'short_corrections_1342_20261215'
points=base.plan()
p03=next(r for r in points if r['point']=='P03')
p08=next(r for r in points if r['point']=='P08')
def read(path):
    im=cv2.imread(str(path))
    assert im is not None,path
    return im
def check(path,point=None):
    im=read(path)
    view=c.inspect_view(im)
    assert view['ok'] and view['anchor_sha256']==base.REF_SHA,(path,view)
    if point:
        cube=c.cube(im,point,points,view=view)
        assert cube['ok'],(path,cube)
        return view['patches'][2][0],cube['distance_px']
checks=sorted(root.glob('session_20261215_160655_835574/check_P03_161[12]*.jpg'))
assert len(checks)>=9
values=[check(p,p03) for p in checks]
print('P03 replays',len(checks),'min lower-left',min(v[0] for v in values),'max target distance',max(v[1] for v in values))
passed=0
checked=set()
for log in sorted(root.glob('session_*/starts.jsonl')):
    for row in map(json.loads,log.read_text().splitlines()):
        if not row['view_ok'] or not row['cube']['ok']:continue
        key=(row['trial'],row['point'])
        for frame in log.parent.glob(f'trial_{key[0]:02d}_{key[1]}_*/frames/front_00000.jpg'):
            if frame not in checked:
                check(frame,row)
                checked.add(frame)
                passed+=1
print('passed trial start images',passed)
assert passed>=13
before=list(root.glob('session_*/third_before.jpg'))
for p in before:check(p)
print('passed session photos',len(before))
im=read(checks[-1])
assert not c.cube(im,p08,points,view=c.inspect_view(im))['ok']
assert not c.inspect_view(np.zeros_like(im))['ok']
locate=c._locate
for target,reason in [((.99,-4,0),'偏移超过'),((.799,-2,0),'左下')]:
    calls=[]
    def inject(a,b,regions,*args):
        result=locate(a,b,regions,*args)
        if regions==c.CABINET:
            calls.append(True)
            # Leave the two raw reference self-checks intact.
            if len(calls)>2:
                result[-1]=target
        return result
    with patch.object(c,'_locate',inject):
        view=c.inspect_view(im)
        assert not view['ok'] and reason in view['reason'],view
assert c._camera_matrix([(.92,16,16)]*4) is None
print('negative controls passed: wrong point, blank, cabinet position, low match, camera offset')
