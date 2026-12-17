"""Ubuntu validation. No hardware or network access, files confined to a temp folder."""
import io, json, contextlib, tempfile, struct, csv
from unittest.mock import patch, Mock
from pathlib import Path
import serial, cv2, numpy as np

def reject(*a,**kw):
    raise AssertionError('No hardware or network allowed')
serial.Serial=reject
cv2.VideoCapture=reject
import run, base as b, frozen as z, feedback as f, episode as e, support as s
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus

class Wire:
    def __init__(self,bus,case):
        self.bus=bus
        self.case=case
        self.tx=[]
        self.is_open=True
        self.buf=b""
        self.injected=False
    def close(self):self.is_open=False
    def reset_input_buffer(self):self.buf=b""
    @property
    def in_waiting(self):return len(self.buf)
    def read(self,n):
        got,self.buf=self.buf[:n],self.buf[n:]
        return got
    def write(self,frame):
        self.tx.append(frame)
        if frame==f.QUERY:
            q=s.DEFAULT_HOME_POSE.copy()
            if ((self.bus.phase=='pre' and self.bus.step==1 and
                (self.case=='persistent' or (self.case=='once' and not self.injected))) or
                (self.case=='static' and self.bus.phase=='stationary')):
                q[4]=544
                self.injected=True
            self.buf=f.build_frame(255,96,struct.pack("<6h",*map(int,q)))
        return len(frame)

class Cam:
    is_connected=False
    def connect(self):self.is_connected=True
    def disconnect(self):self.is_connected=False
    def read_latest(self):return np.zeros((480,640,3),np.uint8)

class Client(z.Client):
    enabled=False
    count=z.EXPECTED_COUNT
    calls=0
    def health(self):
        return dict(b.BASE_EXPECTED,update_count=self.count,adapter_enabled=self.enabled,adapters_merged=self.enabled,
            weight_mode='merged' if self.enabled else 'base_only',rescue_dirs_count=z.EXPECTED_COUNT,merge_for_inference=True,
            velanc_pool_size=100,infer_count=self.calls)
    def switch(self,body):
        assert not (set(body)-{'enabled','load_path','merge_for_inference'})
        if 'load_path' in body:assert body['load_path']==str(z.CHECKPOINT) and not body['enabled']
        self.enabled=body['enabled']
    def monitor_reset(self,metric,alpha):
        return dict(metric=metric,alpha=alpha,threshold=6)
    def monitor_end_episode(self):pass
    def infer(self,q,a,c,prompt,use_monitor):
        self.confirm()
        if self.case=='network' and use_monitor:raise RuntimeError('simulated inference failure')
        self.calls+=1
        if self.case=='stale' and use_monitor:self.count=z.EXPECTED_COUNT+1
        x=np.tile(q,(20,1))
        if self.case=='far' and use_monitor:x[0,1]+=400
        m=dict(metric='max_stall',threshold=6,score=8.0,alarm=True,progress=.1,ema=.1,alpha=.1)
        return x,240.,250.,m if use_monitor else None

def test(case):
    wires=[]
    orig=e.hardware
    def hardware(folder):
        robot=orig(folder)
        robot.cameras=dict(front=Cam(),wrist=Cam())
        return robot
    def connect(bus):
        bus._serial=Wire(bus,case)
        wires.append(bus._serial)
    def ready(self,*a):
        self.observed=dict(ok=True)
        return True
    class Term:
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def wait_key(self,keys,*a):
            bus=wires[-1].bus
            if keys=='nx' and ((case=='resume' and bus.trial==2 and not resumed) or
                              (case not in ('resume','all') and bus.trial>1)):return 'x'
            return {'nx':'n','bx':'x' if case=='no_home' else 'b','sfa':'a' if case=='abort' else
                   'f' if case in ('timeout','fail') or (case=='all' and not client.enabled) else 's',
                   'fa':'f','123456':'3' if case=='fail' else '1'}[keys]
        def poll_key(self):
            bus=wires[-1].bus
            if case=='timeout':return None
            if case=='zero':return 'q'
            if bus.step==12:return 'h' if case=='help' else 'q'
    client=Client(s.DEFAULT_SERVER_URL)
    client.case=case
    with (tempfile.TemporaryDirectory() as tmp,
          patch.object(e,'hardware',hardware),patch.object(NexArmMotorsBus,'connect',connect),
          patch.object(s,'CbreakTerminal',Term),patch.object(b.Session,'check_start',ready),
          patch.object(z,'change',client.switch),patch('time.sleep',lambda t:None),patch('signal.signal',lambda *a:None)):
        root=Path(tmp)
        order=z.plan()
        resumed=False
        client.prepare()
        if case=='all':
            assert len(z.probe(client,order))==20
        out=root/'session_1'
        out.mkdir()
        try:
            run.live(out,order,client)
            if case=='resume':
                client.restore()
                rest=run.history(root)
                assert len(rest)==19 and rest[0]['model']=='B2' and rest[0]['point']=='P08'
                resumed=True
                out=root/'session_2'
                out.mkdir()
                client.prepare()
                run.live(out,rest,client)
        except (SystemExit,RuntimeError) as exc:
            assert case in ('static','persistent','stale','network','far'),exc
            assert wires[-1].bus.tripped and not list(root.glob('session_*/trial_*/meta.json'))
            if case in ('static','far','network'):assert not any(w[4]==97 for w in wires[-1].tx)
            assert not any(w[4]==68 and w[5]==0 for w in wires[-1].tx)
            if case in ('static','persistent'):assert '反馈异常' in str(exc)
            if case=='stale':assert '更新次数' in str(exc)
            if case=='network':assert 'simulated' in str(exc)
            if case=='far':assert '首步' in str(exc)
        else:
            assert case not in ('static','persistent','network','far','stale')
            client.restore()
            assert not client.enabled
            todo=run.history(root,True)
            summary=json.loads((root/'summary.json').read_text())
            metas=sorted(root.glob('session_*/trial_*/meta.json'))
            assert len(metas)==(20 if case in ('resume','all') else 1)
            assert len(todo)==(0 if len(metas)==20 else 20 if case in ('abort','zero') else 19)
            for idx,mp in enumerate(metas):
                m=json.loads(mp.read_text())
                assert m['trial']==idx+1 and m['model']==order[idx]['model']
                traj=[json.loads(l) for l in (mp.parent/'trajectory.jsonl').read_text().splitlines()]
                assert len(traj)==m['frames_saved']==m['steps_executed']==(0 if case=='zero' else 600 if case=='timeout' else 12)
                assert all(r['control_mode']=='policy' and r['state'][4]!=544 for r in traj)
                assert m['feedback_recoveries']==int(case=='once') and not m['human_steps'] and not m['learning']
                if case=='no_home':assert not m['home_reached']
                if case=='help':assert m['outcome']=='fail' and m['end_reason']=='help_requested'
                if case=='timeout':assert m['outcome']=='fail' and m['end_reason']=='timeout'
                if case=='fail':assert m['opened'] and m['stage_result']=='place'
            if case=='all':
                assert summary['paired']['Base']==dict(n=10,success=0,opened=0)
                assert summary['paired']['B2']==dict(n=10,success=10,opened=10)
                assert summary['by_point_group']['other']['B2']['success']==8
                assert summary['by_point_group']['used']['Base']['n']==2
                assert len(list(csv.DictReader((root/'pairs.csv').open())))==10
                m['update_count']=z.EXPECTED_COUNT-1
                mp.write_text(json.dumps(m))
                try:run.history(root)
                except SystemExit:pass
                else:raise AssertionError('stale ledger accepted')
        assert wires and all(not w.is_open for w in wires)

def http():
    d=np.zeros((8,8,3),np.uint8)
    for enabled in [True,False]:
        for actual,count,ok in [(enabled,z.EXPECTED_COUNT,True),(not enabled,z.EXPECTED_COUNT,False),(enabled,z.EXPECTED_COUNT-1,False),(enabled,z.EXPECTED_COUNT+1,False)]:
            c=z.Client(s.DEFAULT_SERVER_URL)
            c.expected_enabled=enabled
            c.conn=Mock()
            resp=c.conn.getresponse.return_value
            resp.status=200
            resp.read.return_value=json.dumps(dict(adapter_enabled=actual,update_count=count,
               actions=np.zeros((20,6)).tolist(),infer_ms=10)).encode()
            try:c.infer(s.DEFAULT_HOME_POSE,d,d,'test',use_monitor=True)
            except RuntimeError:assert not ok
            else:assert ok
    print('PASS inference replies require the correct adapter state at count 11')

if __name__=='__main__':
    with patch('http.client.HTTPConnection',reject),patch('subprocess.run',reject):
        http()
        schedule=z.plan()
        assert len(schedule)==20 and sum(x['model']=='Base' for x in schedule[::2])==5
        with (b.ROOT/'outputs/ood_base_only_20261214/ood_trials.csv').open() as file:
            for r,a,d in zip(csv.DictReader(file),schedule[::2],schedule[1::2],strict=True):
                assert a['point']==d['point']==r['point'] and a['model']!=d['model']
                im=cv2.imread(str(Path(r['episode_dir'])/'frames/front_00000.jpg'))
                with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                    assert b.Session(Path(tmp),[a]).check_start(1,s.DEFAULT_HOME_POSE,im)
                print('PASS paired view',a['point'])
        for case in ('all','resume','timeout','help','abort','fail','no_home','zero','once','persistent','static','network','stale','far'):
            with contextlib.redirect_stdout(io.StringIO()):test(case)
            print("PASS",case)
