"""Coarse view-consistency check only. No metric calibration or robot I/O."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

CABINET = ((351,94,95,79), (465,171,102,80), (331,207,99,103))
# Front lip below the pale top corner, in the original 13:42 image.
FRONT_LIP = (390,180,70,69)
# Base and three non-cabinet landmarks. Never fit a transform to the drawer or cube.
LANDMARKS = ((20,228,50,60), (339,21,88,38), (530,14,76,50), (565,232,56,90))
DAY_LANDMARKS = (LANDMARKS[0], LANDMARKS[1], (518,10,48,50), LANDMARKS[3])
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


def _camera_matrix(matches,regions=LANDMARKS):
    """Least-squares similarity, using all four independent observations."""
    ref=np.array([(x+w/2,y+h/2) for x,y,w,h in regions])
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


def _top_evidence(ref, edge, patches):
    """Require all three contours at their measured offsets, plus the drawer lip."""
    # No second search on blurred edges. Check the exact position from the
    # fine-scale match in each region. Only the front lip gets its own search.
    coarse_ref=cv2.GaussianBlur(ref,(13,13),2.)
    coarse_edge=cv2.GaussianBlur(edge,(13,13),2.)
    scores=[]
    for (x,y,w,h),(_,dx,dy) in zip(CABINET,patches):
        a=coarse_ref[y:y+h,x:x+w]
        b=coarse_edge[y+dy:y+dy+h,x+dx:x+dx+w]
        scores.append(round(float(cv2.matchTemplate(b,a,cv2.TM_CCOEFF_NORMED)[0,0]),3))
    lip,=_locate(ref,edge,[FRONT_LIP])
    _,dx,dy=patches[0]
    s,x,y=lip
    ok=min(scores)>=.85 and s>=.85 and max(abs(x),abs(y))<=3 and max(abs(x-dx),abs(y-dy))<=1
    return dict(ok=ok,contours=scores,front=lip)


def inspect_view(im):
    """Compare a small camera shift with a previously verified P03 start.

    Always check the landmarks. A cabinet shift in the opposite direction
    to a camera shift can look correct in the raw image.
    No inference, recording or robot commands use the resampled image.
    """
    votes,raw=match(im)
    info=dict(ok=False,raw_votes=votes,raw_patches=raw,patches=raw,matrix=None)
    data=Path(__file__).with_name("camera_anchor_p03.jpg").read_bytes()
    if hashlib.sha256(data).hexdigest()!=ANCHOR_SHA:
        raise ValueError("相机参考照片校验失败")
    anchor=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    approved,original=match(anchor)
    if approved<2 or any(max(abs(x),abs(y))>1 for _,x,y in original):
        raise ValueError("P03 校正参考与 13:42 工位不符")
    ref=_edge(cv2.cvtColor(anchor,cv2.COLOR_BGR2GRAY))
    # Choose using external landmarks only. The cabinet is an independent check.
    from base import REF_SHA,verify
    day=Path(__file__).with_name("ood_fixed_1342.jpg")
    verify(day,REF_SHA)
    edge=_edge(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    # A slanted edge can match multiple positions before rotation correction.
    # Prefer the daytime reference whenever all four external marks agree.
    # Try the verified P03 reference only if the first geometric fit fails.
    # A failed cabinet or cube check never triggers another reference.
    attempts=[]
    for reference,regions,sha in ((_edge(cv2.imread(str(day),0)),DAY_LANDMARKS,REF_SHA),(ref,LANDMARKS,ANCHOR_SHA)):
        marks=_locate(reference,edge,regions,22)
        audit=dict(sha=sha,landmarks=marks)
        attempts.append(audit)
        if sum(score<.75 for score,_,_ in marks)>1:
            audit["reason"]="多处固定参照不清晰或被遮挡"
            continue
        transform=_camera_matrix(marks,regions)
        if transform is None:
            audit["reason"]="相机偏移过大或固定参照位置不一致"
            continue
        matrix,angle,error=transform
        aligned=cv2.warpAffine(im,matrix,(640,480))
        aligned_edge=_edge(cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY))
        refined=_locate(reference,aligned_edge,regions,5)
        audit["aligned"]=refined
        if not all(s>=.75 and max(abs(x),abs(y))<=2 for s,x,y in refined):
            audit["reason"]="校正后固定参照仍未全部匹配，请检查视角和遮挡"
            continue
        ref=reference
        info.update(landmarks=marks,anchor_sha256=sha,aligned_landmarks=refined)
        break
    else:
        return dict(info,reference_checks=attempts,reason=" / ".join(dict.fromkeys(a["reason"] for a in attempts)))
    info["reference_checks"]=attempts
    patches=_locate(ref,aligned_edge,CABINET)
    _,ood=match(aligned)
    # Only the pale top can use a second scale. Never fit to the cabinet,
    # replace the reference, or discard an out-of-bounds position.
    retry_top=(.70<=patches[0][0]<.80 and all(s>=.80 for s,_,_ in patches[1:]))
    info.update(angle_deg=round(angle,3),max_error_px=round(error,2),
                patches=patches,aligned_ood=ood)
    if any(max(abs(x),abs(y))>3 for _,x,y in patches+ood):
        return dict(info,reason="校正后柜体偏移超过 3 像素")
    if retry_top:
        info["top_check"]=_top_evidence(ref,aligned_edge,patches)
        if not info["top_check"]["ok"]:
            return dict(info,reason="柜体轮廓和抽屉前沿未能共同确认，请检查反光、遮挡和抽屉位置")
    elif any(s<.80 for s,_,_ in patches):
        labels=("柜顶","柜体右侧","柜体左下")
        missed="、".join(label for label,(s,_,_) in zip(labels,patches) if s<.80)
        return dict(info,reason=f"{missed}图像匹配不足，请检查反光和遮挡")
    return dict(info,ok=True,matrix=matrix.tolist())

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

