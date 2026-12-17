"""Local camera alignment viewer. Opens only on loopback. A button starts the camera."""
import base64,datetime,json,os,secrets,struct,subprocess,sys,threading,time,webbrowser
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
root=Path(__file__).resolve().parent
route='/'+secrets.token_urlsafe(18)+'/'
class Stream:
    def __init__(self):
        self.lock=threading.RLock()
        self.p=None; self.latest=None; self.err=''; self.active=0.; self.seq=0
    def stop(self):
        with self.lock:
            p=self.p;self.p=None;self.latest=None;self.err=''
            if p and p.poll() is None:p.terminate()
    def start(self,mode):
        with self.lock:
            if self.p is not None: return
            self.latest=None;self.err='';self.active=time.monotonic()
            worker='/home/kaisang/GuardAdapt/outputs/nexarm_camera_restore_20261212/source.py'
            args=['/home/kaisang/GuardAdapt/.venv/bin/python','-B','-u',worker,'--'+mode]
            if not Path('/home/kaisang/GuardAdapt').is_dir() or sys.platform=='darwin':
                args=['/usr/bin/ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','ubuntu',' '.join(args)]
            p=self.p=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            threading.Thread(target=self.read,args=(p,),daemon=True).start()
    def read(self,p):
        error=''
        try:
            while True:
                raw=p.stdout.read(8)
                if len(raw)!=8:break
                n,m=struct.unpack('!II',raw)
                if n>20000 or m>2000000:raise ValueError('SSH 输出无效，请检查远端环境')
                meta=json.loads(p.stdout.read(n))
                jpg=p.stdout.read(m)
                if len(jpg)!=m:raise ValueError('图像不完整')
                with self.lock:
                    if self.p is not p:break
                    self.seq+=1
                    self.latest=(meta,jpg,time.monotonic(),self.seq)
        except Exception as ex:error=str(ex)
        finally:
            try:p.wait(timeout=1)
            except subprocess.TimeoutExpired:p.terminate()
            error=error or p.stderr.read().decode(errors='replace')[-400:].strip()
            with self.lock:
                if self.p is p:
                    self.p=None;self.latest=None;self.err=error or '连接结束'
    def state(self):
        with self.lock:
            self.active=time.monotonic()
            if not self.latest:return dict(running=self.p is not None,error=self.err)
            meta,jpg,ts,num=self.latest
            return dict(running=True,meta=meta,jpg=base64.b64encode(jpg).decode(),seq=num,age=time.monotonic()-ts)
    def save(self):
        with self.lock:
            if not self.latest or time.monotonic()-self.latest[2]>1.5:raise ValueError('需要新鲜画面')
            meta,jpg,ts,num=self.latest
            if meta['origin']!='/dev/cam_third':raise ValueError('仅允许保存实时相机画面')
            folder=root/'captures';folder.mkdir(exist_ok=True)
            dest=folder/(datetime.datetime.now().strftime('front_%Y%m%d_%H%M%S_%f'))
            dest.with_suffix('.jpg').write_bytes(jpg)
            dest.with_suffix('.json').write_text(json.dumps(dict(meta,seq=num),ensure_ascii=False,indent=2))
            return dict(saved=str(dest.with_suffix('.jpg')))
s=Stream()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,data,kind='application/json',status=200):
        if not isinstance(data,bytes):data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind if kind.startswith('image/') else kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        try:self.wfile.write(data)
        except (ConnectionResetError,BrokenPipeError):pass
    def do_GET(self):
        if self.path==route:self.reply((root/'alignment.html').read_bytes(),'text/html')
        elif self.path==route+'training_000000.png':self.reply((root/'training_000000.png').read_bytes(),'image/png')
        elif self.path==route+'last_1212.jpg':self.reply((root/'last_1212.jpg').read_bytes(),'image/jpeg')
        elif self.path==route+'state':self.reply(s.state())
        else:self.send_error(404)
    def do_POST(self):
        if self.headers.get('Origin')!=origin or self.headers.get('Host')!=origin[7:] or not self.path.startswith(route):
            self.send_error(403);return
        op=self.path[len(route):]
        try:
            if op=='start':s.start('replay' if '--replay' in sys.argv else 'camera')
            elif op=='stop':s.stop()
            elif op=='save':self.reply(s.save());return
            else:self.send_error(404);return
            self.reply({'ok':True})
        except Exception as ex:self.reply(dict(error=str(ex)))
if __name__=='__main__':
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    origin='http://127.0.0.1:'+str(server.server_port)
    print('在本机浏览器打开以下地址。结束时回到终端按 Ctrl+C。',flush=True)
    print(origin+route,flush=True)
    def guard():
        while True:
            time.sleep(1)
            if s.p and time.monotonic()-s.active>15:s.stop()
    threading.Thread(target=guard,daemon=True).start()
    if '--no-open' not in sys.argv:webbrowser.open(origin+route)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:s.stop();server.server_close()

