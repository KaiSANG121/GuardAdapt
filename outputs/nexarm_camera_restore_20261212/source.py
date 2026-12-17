"""Third camera only. --check and --replay use recorded data and never open a camera."""
from pathlib import Path
import sys,cv2,numpy as np,json,time,subprocess,struct,os,shutil
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
ref=cv2.imread(str(root/'training_000000.png'),cv2.IMREAD_GRAYSCALE)
assert ref.shape==(480,640)
# desk, base, backdrop & three independent drawer checks. x0,y0,x1,y1, min correlation
rois=[(40,299,123,372,.87),(96,1,256,84,.90),(342,1,450,82,.88),(578,239,639,348,.88),
      (373,145,464,219,.81),(468,246,586,321,.81),(351,221,442,359,.81)]
def match(bgr):
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    pts=[]
    for x,y,r,b,th in rois:
        left,top=max(0,x-50),max(0,y-50)
        patch=ref[y:b,x:r]
        window=gray[top:b+50,left:r+50]
        res=cv2.matchTemplate(window,patch,cv2.TM_CCOEFF_NORMED)
        _,coef,_,(u,v)=cv2.minMaxLoc(res)
        dx=u+left-x;dy=v+top-y
        pts.append([int(dx),int(dy),round(coef,3),bool(coef>=th and abs(dx)<49 and abs(dy)<49)])
    return pts
def check():
    groups={}
    for f in ['training_000000.png','clean_1211.jpg','last_1212.jpg']:
        print(f,match(cv2.imread(str(root/f))))
    ds=Path.home()/'datasets/nexarm_drawer_50_v21/videos/chunk-000/observation.images.front'
    for i,f in enumerate(sorted(ds.glob('episode_*.mp4'))):
        cap=cv2.VideoCapture(str(f));ok,frame=cap.read();cap.release()
        assert ok
        groups.setdefault('training',[]).append(match(frame))
    for k in ('clean_base','shift_v2_base_retest_v2','shift_v2_pool_eval_v2'):
        for f in sorted((root.parent/('episodes_'+k)).glob('*/frames/front_00000.jpg')):
            groups.setdefault(k,[]).append(match(cv2.imread(str(f))))
    for k,g in groups.items():
        a=np.array(g)
        good=(a[:,:,3]>0)&(np.max(np.abs(a[:,:,:2]),axis=-1)<=5)
        print(k,len(g),'match+5px',good.sum(0),'at least 3+3',((good[:,:4].sum(1)>=3)&(good[:,4:].sum(1)==3)).sum(),'range',np.round(a[:,:,2].min(0),2))
    (root/'recorded_checks.json').write_text(json.dumps(groups))
def send(im,origin,ctrl):
    ok,j=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,94])
    if not ok: raise ValueError('JPEG')
    meta=json.dumps(dict(origin=origin,points=match(im),controls=ctrl,time=time.time())).encode()
    sys.stdout.buffer.write(struct.pack('!II',len(meta),len(j))+meta+j.tobytes());sys.stdout.buffer.flush()
def worker():
    if '--replay' in sys.argv:
        for k in range(90):
            f=['last_1212.jpg','clean_1211.jpg','training_000000.png'][k//30]
            send(cv2.imread(str(root/f)),'回放 '+f,{});time.sleep(.11)
        return
    if '--camera' not in sys.argv: raise SystemExit('Requires --camera or --replay')
    cam='/dev/cam_third'
    if not os.path.exists(cam) or os.path.realpath(cam)==os.path.realpath('/dev/cam_wrist'):raise SystemExit('请检查 /dev/cam_third 映射')
    if shutil.which('fuser') and subprocess.run(['fuser','-s',os.path.realpath(cam)]).returncode==0:
        raise SystemExit('第三相机正被占用，请先退出采数或 rollout。')
    cap=cv2.VideoCapture(cam,cv2.CAP_V4L2)
    try:
        if not cap.isOpened():raise SystemExit('无法打开第三相机')
        cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,640);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
        cap.set(cv2.CAP_PROP_FPS,30);cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
        ctrl={'format':''.join(chr(int(cap.get(cv2.CAP_PROP_FOURCC))>>i&255) for i in (0,8,16,24)),'fps':cap.get(cv2.CAP_PROP_FPS)}
        if shutil.which('v4l2-ctl'):
            r=subprocess.run(['v4l2-ctl','-d',cam,'--get-ctrl=power_line_frequency,auto_exposure,exposure_time_absolute,white_balance_automatic,white_balance_temperature'],capture_output=True,text=True)
            for l in r.stdout.splitlines():
                if ': ' in l:
                    key,v=l.split(': ',1);ctrl[key.strip()]=v.split()[0]
        last=time.monotonic()
        while True:
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(480,640):raise SystemExit('无图像或分辨率并非 640 × 480，请检查设备。')
            if time.monotonic()-last<.09:continue
            last=time.monotonic()
            send(im,cam,ctrl)
    finally:
        cap.release()
if __name__=='__main__':
    if '--check' in sys.argv:check()
    else:
        try:worker()
        except BrokenPipeError:os._exit(0)

