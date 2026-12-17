"""End-to-end client simulation. No robot, camera, HTTP, session file or global state changes."""
from test_feedback import *
from unittest.mock import patch
class DummyHTTP:
    def __init__(self,*a):pass
    def health(self):return dict(run.BASE_EXPECTED,update_count=1)
    def infer(self,q,a,b,prompt,use_monitor=False):
        assert not use_monitor and 1700<=q[4]<=2850
        return np.tile(r.DEFAULT_HOME_POSE,(20,1)),10.,12.,None
    def close(self):pass
class TTY:
    is_tty=True
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def wait_key(self,keys,*a):return 'n' if 'n' in keys else 'f'
    def poll_key(self):return None
    def flush(self):pass
class FakeCam:
    is_connected=True
    def read_latest(self):return np.zeros((8,8,3),np.uint8)
    def disconnect(self):self.is_connected=False
def test_case(kind):
    holder={}
    class Rig(f.FeedbackFollower):
        def __init__(self,config,*args):
            cfg=r.NexArmFollowerConfig(port='/dev/null',baudrate=1000000,id='test_only',cameras={})
            super().__init__(cfg,*args)
            self.cameras=dict(front=FakeCam(),wrist=FakeCam())
            holder['rig']=self
        def connect(self,calibrate=False):
            w=holder['wire']=Wire()
            self.bus._serial=w
            w.receipts=[pkt(r.DEFAULT_HOME_POSE)]*450
            if kind=='once':w.receipts[8]=pkt(q1)
            if kind=='persistent':w.receipts[8:11]=[pkt(q1)]*3
            if kind=='before':w.receipts[:2]=[pkt(q1)]*2
            self.configure()
    class S(run.Session):
        def check_start(self,i,state,im):
            self.observed={'ok':True}
            return True
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)
        session=S(out,run.plan()[6:],1)
        argv=run.launch_args(out,session.order)+['--skip-camera-lock','--max-steps','12']
        with (patch.object(r,'FeedbackFollower',Rig), patch.object(r,'PolicyHTTPClient',DummyHTTP),
              patch.object(r,'CbreakTerminal',TTY),patch.object(sys,'argv',argv),
              patch('time.sleep',lambda t:None),patch.object(r.cv2,'imwrite',return_value=True),
              patch('subprocess.run',side_effect=RuntimeError('no subprocess allowed'))):
            try:r.main(session)
            except SystemExit as e:
                if kind not in ['persistent','before'] or '反馈异常' not in str(e):raise
            else:assert kind in ['ok','once']
        b=holder['rig'].bus;w=holder['wire']
        assert not w.is_open
        lines=list(map(json.loads,(out/'feedback.jsonl').read_text().splitlines()))
        if kind in ['persistent','before']:
            assert not list(out.glob('*/meta.json'))
            assert b.tripped and lines[-1]['event']=='stop'
            assert sum(fm[4]==97 for fm in w.tx)==(1 if kind=='persistent' else 0)
            assert all(v['phase']!='home_begin' for v in lines)
            if kind=='persistent':assert w.tx[-3:]==[f.QUERY]*3
        else:
            episodes=json.loads((out/'session_summary.json').read_text())['episodes']
            assert [m['trial'] for m in episodes]==[7,8,9,10]
            assert all(m['steps_executed']==12 for m in episodes)
            assert sum(m['feedback_recoveries'] for m in episodes)==int(kind=='once')
            assert sum(fm[4]==98 and fm[5] for fm in w.tx)==1
            if kind=='once':
                event=next(x for x in lines if x.get('reason'))
                assert event['trial']==7 and event['step']==1
if __name__=='__main__':
    for kind in ['ok','once','persistent','before']:
        with contextlib.redirect_stdout(io.StringIO()):test_case(kind)
        print('PASS simulated',kind)
