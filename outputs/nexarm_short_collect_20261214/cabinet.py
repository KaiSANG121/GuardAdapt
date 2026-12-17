"""Coarse view-consistency check only. No metric calibration or robot I/O."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

CABINET = ((351,94,95,79), (465,171,102,80), (331,207,99,103))
# Base and three non-cabinet landmarks. Never fit a transform to the drawer or cube.
LANDMARKS = ((20,228,50,60), (339,21,88,38), (530,14,76,50), (565,232,56,90))
ANCHOR_SHA = "9bca5556a17429bade1069dcc6606533cf22f812dce76ae10dc351516e1f5caa"

def _edge(gray):
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)

def _locate(ref_e, gray_e, regions, r=16):
    patches=[]
    for x,y,w,h in regions:
        left,top=max(0,x-r),max(0,y-r)
        result=cv2.matchTemplate(gray_e[top:y+h+r,left:x+w+r],ref_e[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
        _,score,_,(u,v)=cv2.minMaxLoc(result)
        patches.append((round(score,3),u+left-x,v+top-y))
    return patches


def match(im):
    ref=cv2.imread(str(Path(__file__).with_name("ood_fixed_1342.jpg")),0)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    if gray.shape!=ref.shape or gray.shape!=(480,640):
        raise ValueError("需要 640×480 的原始第三视角")
    patches=_locate(_edge(ref),_edge(gray),CABINET)
    votes=sum(s>=.70 and max(abs(dx),abs(dy))<=8 for s,dx,dy in patches)
    return votes,patches


def _camera_matrix(matches):
    """Least-squares similarity, using all four independent observations."""
    ref=np.array([(x+w/2,y+h/2) for x,y,w,h in LANDMARKS])
    seen=ref+np.array([(dx,dy) for _,dx,dy in matches])
    a,b=seen-seen.mean(0),ref-ref.mean(0)
    dot=(a*b).sum()
    cross=(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()
    linear=np.array([[dot,-cross],[cross,dot]])/(a*a).sum()
    shift=ref.mean(0)-linear@seen.mean(0)
    angle=float(np.degrees(np.arctan2(cross,dot)))
    scale=float(np.linalg.norm(linear[:,0]))
    residual=float(np.linalg.norm(seen@linear.T+shift-ref,axis=1).max())
    center=float(np.linalg.norm(linear@[320,240]+shift-[320,240]))
    if abs(angle)>2.25 or abs(scale-1)>.01 or residual>2 or center>12:
        return None
    return np.column_stack([linear,shift]),angle,residual


def inspect_view(im):
    """Compare a small camera shift with a previously verified P03 start.

    The raw check is unchanged. The second path needs agreement across fixed
    landmarks and all three independent cabinet regions in reference coordinates.
    No inference, recording or robot commands use the resampled image.
    """
    votes,raw=match(im)
    info=dict(ok=votes>=2,raw_votes=votes,raw_patches=raw,patches=raw,matrix=None)
    if info["ok"]:
        return info
    data=Path(__file__).with_name("camera_anchor_p03.jpg").read_bytes()
    if hashlib.sha256(data).hexdigest()!=ANCHOR_SHA:
        raise ValueError("相机参考照片校验失败")
    anchor=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    approved,original=match(anchor)
    if approved<2 or any(max(abs(x),abs(y))>1 for _,x,y in original):
        raise ValueError("P03 校正参考与 13:42 工位不符")
    ref=_edge(cv2.cvtColor(anchor,cv2.COLOR_BGR2GRAY))
    landmarks=_locate(ref,_edge(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)),LANDMARKS,22)
    info.update(landmarks=landmarks,anchor_sha256=ANCHOR_SHA)
    if any(s<.75 for s,_,_ in landmarks):
        return dict(info,reason="工位固定参照不清晰或被遮挡")
    transform=_camera_matrix(landmarks)
    if transform is None:
        return dict(info,reason="相机偏移过大或固定参照位置不一致")
    matrix,angle,error=transform
    aligned=cv2.warpAffine(im,matrix,(640,480))
    patches=_locate(ref,_edge(cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)),CABINET)
    _,ood=match(aligned)
    # Compare the actual position in the original OOD view as well as the
    # evening reference. Do not accept a moved cabinet by matching its shape.
    ok=all(s>=.80 and max(abs(x),abs(y))<=3 for s,x,y in patches)
    ok=ok and all(max(abs(x),abs(y))<=3 for _,x,y in ood)
    info.update(ok=ok,angle_deg=round(angle,3),max_error_px=round(error,2),
                patches=patches,aligned_ood=ood)
    if ok:
        info["matrix"]=matrix.tolist()
    else:
        info["reason"]="校正后柜体位置或形状仍与参考不符"
    return info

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


def cube(bgr,row,rows,*,view=None):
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
    raw={}
    if view and view["ok"] and view["matrix"] is not None:
        raw=dict(raw_x=round(float(x),1),raw_y=round(float(y),1))
        x,y=np.asarray(view["matrix"])@[x,y,1]
    distances={r['point']:math.hypot(x-r['x_px'],y-r['y_px']) for r in rows}
    nearest=min(distances,key=distances.get)
    d=distances[row['point']]
    return dict(ok=nearest==row['point'] and d<=10,nearest=nearest,x=round(float(x),1),
                y=round(float(y),1),distance_px=round(d,2),area=int(stats[k,4]),**raw)

