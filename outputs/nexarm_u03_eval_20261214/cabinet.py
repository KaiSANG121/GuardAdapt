"""Coarse view-consistency check only. No metric calibration or robot I/O."""
from pathlib import Path
import cv2

def _edge(gray):
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

def match(im):
    ref=cv2.imread(str(Path(__file__).with_name("ood_fixed_1342.jpg")),0)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    if gray.shape!=ref.shape or gray.shape!=(480,640):
        raise ValueError("需要 640×480 的原始第三视角")
    ref_e=_edge(ref)
    gray_e=_edge(gray)
    patches=[]
    for x,y,w,h in [(351,94,95,79),(465,171,102,80),(331,207,99,103)]:
        r=16
        result=cv2.matchTemplate(gray_e[y-r:y+h+r,x-r:x+w+r],ref_e[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
        _,score,_,(u,v)=cv2.minMaxLoc(result)
        patches.append((round(score,3),u-r,v-r))
    votes=sum(s>=.70 and max(abs(dx),abs(dy))<=8 for s,dx,dy in patches)
    return votes,patches

def capture():
    camera=cv2.VideoCapture('/dev/cam_third',cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError('第三视角打开失败')
        camera.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH,640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        for _ in range(12):
            ok,im=camera.read()
        if not ok:
            raise RuntimeError('第三视角取帧失败')
        return im
    finally:
        camera.release()


def cube(bgr,row,rows):
    import math
    mask=cv2.inRange(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV),(18,85,85),(38,255,255))
    mask[:70]=0
    mask[:,410:]=0
    mask[:,:110]=0
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    ids=[k for k in range(1,len(stats)) if 300<=stats[k,4]<=1800]
    if len(ids)!=1:
        return dict(ok=False,nearest='无法唯一识别',count=len(ids))
    k=ids[0]
    x,y=centers[k]
    distances={r['point']:math.hypot(x-r['x_px'],y-r['y_px']) for r in rows}
    nearest=min(distances,key=distances.get)
    d=distances[row['point']]
    return dict(ok=nearest==row['point'] and d<=10,nearest=nearest,x=round(float(x),1),
                y=round(float(y),1),distance_px=round(d,2),area=int(stats[k,4]))

