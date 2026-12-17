"""No I/O with real ports or HTTP. Replays traces and injects invalid replies on a fake transport."""
import json,time,tempfile,sys,contextlib,io
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import serial
serial.Serial=lambda *a,**k: (_ for _ in ()).throw(AssertionError("real port blocked"))
import feedback as f
import run, paired_rollout as r
import numpy as np
HERE=Path(__file__).resolve().parent
class Wire:
    is_open=True
    def __init__(self):self.receipts=[];self.tx=[];self.buf=b''
    def close(self):self.is_open=False
    def reset_input_buffer(self):self.buf=b''
    def write(self,frame):
        self.tx.append(frame)
        if frame==f.QUERY:self.buf=self.receipts.pop(0)
        return len(frame)
    def read(self,n):
        got=self.buf[:n];self.buf=self.buf[n:]
        return got
    @property
    def in_waiting(self):return len(self.buf)
def pkt(q):
    return f.build_frame(255,96,f.struct.pack('<6h',*map(int,q)))
q0=[2086,1447,1582,1407,2052,1357]
q1=[2086,1447,1582,2048,544,1357]
q2=[2086,1447,1583,1406,2053,1357]
q3=[2086,1441,1584,1406,2053,1357]
def bus(d):
    obj=f.FeedbackBus(SimpleNamespace(port='/dev/null',baudrate=1000000),d,r.SAFE_MIN,r.SAFE_MAX)
    obj._serial=Wire()
    return obj
def test_static():
    a=json.loads((HERE/'static_141525.json').read_text())
    assert len(a['rows'])==140
    with tempfile.TemporaryDirectory() as tmp:
        b=bus(tmp)
        for v in a['rows']:
            p=bytes.fromhex(v['rx'])
            assert list(f.parse_position(p))==v['q']
            b._serial.receipts.extend([p]*(2 if b.last is None else 1))
            assert b.read_positions()==v['q']
        assert b.recoveries==0 and not b.tripped
        b.disconnect()
    print('Static raw frame checks OK')
def test_errors():
    ok=pkt(q0)
    bad=[b'',ok[:-1],ok+b'X',ok[:-1]+bytes([ok[-1]^1]),
         ok[:-1]+bytes([(~sum(ok[2:5]))&255]),f.build_frame(255,97,ok[5:-1]),
         f.build_frame(1,96,ok[5:-1]),pkt(q1),pkt([2086,1447,1582,2048,2052,1357]),pkt([0]*6)]
    for packet in bad:
        with tempfile.TemporaryDirectory() as tmp:
            b=bus(tmp)
            b._serial.receipts=[ok,ok,packet,pkt(q2),pkt(q3)]
            assert b.read_positions()==q0 and b.read_positions()==q3
            assert b.recoveries==1 and not b.tripped and len(b._serial.tx)==5
            assert set(b._serial.tx)=={f.QUERY}
            b.disconnect()
    for rest in [[pkt(q1),pkt(q1),pkt(q3)],[pkt(q1),ok,pkt(q1)],[b'',b'',b''],[ok,pkt(q1),ok,ok,pkt(q1)],[pkt(q1),ok,pkt([2086,1447,1582,1455,2052,1357])]]:
        with tempfile.TemporaryDirectory() as tmp:
            b=bus(tmp)
            b._serial.receipts=[ok,ok]+rest
            assert b.read_positions()==q0
            try:
                while b._serial.receipts:b.read_positions()
            except f.FeedbackFault: pass
            assert b.tripped
            for fn in [lambda:b.write_positions(q2),lambda:b.set_torque(True),lambda:b.write_motion_params(50),lambda:b.read_positions(),lambda:b.exit_lerobot_mode()]:
                try:fn()
                except f.FeedbackFault:pass
                else:raise AssertionError('write after fault')
            assert set(b._serial.tx)=={f.QUERY}
            b.disconnect()
    with tempfile.TemporaryDirectory() as tmp:
        cfg=r.NexArmFollowerConfig(port='/dev/null',baudrate=1000000,id='feedback_test',cameras={})
        robot=f.FeedbackFollower(cfg,tmp,r.SAFE_MIN,r.SAFE_MAX)
        b=robot.bus
        b._serial=w=Wire()
        w.receipts=[ok]*6+[pkt(q1)]*3
        robot.configure()
        assert [m[4] for m in w.tx]==[96,96,56,98,96,96]
        prev=len(w.tx)
        b.before_first_action(q0)
        assert w.tx[prev:]==[f.QUERY,f.QUERY]
        try:robot.get_observation()
        except f.FeedbackFault:pass
        else:raise AssertionError("should stop")
        robot.disconnect()
        assert w.tx[prev:]==[f.QUERY]*5 and not w.is_open
    print('Fault rejection, re-read, start, disconnect passed')
def historical():
    out=HERE.parents[0]
    cases=[]; events=[]; n=0; arm=0
    for folder in sorted(out.glob('*')):
        if not folder.name.startswith(('episodes_','ood_base_only','clean_pairs_')):continue
        for p in sorted(folder.glob('**/trajectory.jsonl')):
            a=[json.loads(t) for t in p.read_text().splitlines() if t]
            if len(a)<4:continue
            q=np.array([v['state'] for v in a],dtype=int)
            n+=len(q)
            steps=np.where((np.abs(np.diff(q[:,:5],axis=0))>300).any(1))[0]
            glitches=np.where(q[:,4]==544)[0].tolist()
            if len(steps):arm+=1
            if glitches:
                assert glitches==[1]
                events.append(dict(path=str(p),values=q[:4].tolist(),cmd=[r.get('safe_act') for r in a[:3]]))
            cases.append((p,q))
    assert len(events)>0
    results=dict(n=n,episodes=len(cases),count544=len(events),arm_jump_episodes=arm,events=events)
    for ev in events:
        with tempfile.TemporaryDirectory() as tmp:
            b=bus(tmp)
            q=ev['values']
            b._serial.receipts=list(map(pkt,[q[0]]+q))
            assert b.read_positions()==q[0]
            assert b.read_positions()==q[3] and b.recoveries==1
            b.disconnect()
    # Exercise the real state filter over the matching Clean/OOD evaluation code path.
    count=0; total=0
    for path,q in cases:
        if '/episodes_' in str(path):continue
        with tempfile.TemporaryDirectory() as tmp:
            b=bus(tmp)
            b._serial.receipts=[pkt(q[0])]+list(map(pkt,q))
            while b._serial.receipts:
                v=b.read_positions()
                assert v[4]!=544 and v==list(b.last)
            assert b.recoveries==int(q[1,4]==544)
            count+=1;total+=len(q)
            b.disconnect()
    results.update(evaluation_runs=count,evaluation_samples=total)
    (HERE/'history_test.json').write_text(json.dumps(results,indent=1))
    return {k:v for k,v in results.items() if k!='events'}
def test_resume():
    rows=run.plan()
    done,rej=run.history(run.RESULT,rows)
    assert not rej and sorted(done)==[1,2,3,4,5,6]
    remaining=run.remaining(rows,done)
    assert [m['point'] for m in remaining]==['P09','P02','P07','P06']
    argv=run.launch_args(HERE,remaining)
    assert argv[argv.index('--num-episodes')+1]=='4' and '--guardadapt' not in argv
    return [r['point'] for r in remaining]
if __name__=='__main__':
    with patch('time.sleep',lambda x:None),contextlib.redirect_stdout(io.StringIO()):
        test_static()
        test_errors()
        stats=historical()
        rem=test_resume()
    print('PASS static, new replies, fault handling, simulated configure/disconnect, history, schedule',stats,rem)

