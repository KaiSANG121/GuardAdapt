"""On-site approved follower mode/query only. No torque command or goal or parameter writes."""
import os,subprocess,fcntl,time,json,struct,datetime
from pathlib import Path
from collections import Counter
from lerobot.motors.nexarm.nexarm import NexArmMotorsBus, build_frame
QUERY=build_frame(255,96)
ENTER=build_frame(255,68,b'\x01')
LEAVE=build_frame(255,68,b'\x00')
class StaticProbe(NexArmMotorsBus):
    def _send(self,frame,expect_reply=True,reply_timeout=.15):
        if frame not in (ENTER,LEAVE,QUERY): raise RuntimeError("write denied")
        self.tx.append([time.monotonic(),frame.hex()])
        return super()._send(frame,expect_reply,reply_timeout)
    def _try_parse(self,buf):
        raw=bytes(buf)
        self.rx=raw
        ans=super()._try_parse(buf)
        if ans is not None:
            self.rx=raw[:len(raw)-len(buf)]
        return ans
def main():
    lock=open('outputs/nexarm_clean_pairs_20261212/session.lock','r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p='/dev/nexarm_follower'
    if not os.path.samefile(p,'/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0'):raise SystemExit('mapping')
    chk=subprocess.run(['fuser',p,'/dev/nexarm_leader','/dev/cam_third','/dev/cam_wrist'],capture_output=True)
    if chk.returncode!=1 or chk.stderr.strip():raise SystemExit("busy")
    out=Path(__file__).parent/('static_'+datetime.datetime.now().strftime('%H%M%S')+'.json')
    b=StaticProbe(p)
    rows=[];b.tx=[]
    b.connect()
    try:
        time.sleep(1.5)
        b.enter_lerobot_mode()
        for i in range(140):
            if i in (20,60,100):time.sleep(.45)
            b.rx=b''
            start=time.monotonic()
            res=b._send(QUERY)
            ms=round((time.monotonic()-start)*1e3,2)
            status='no_reply' if res is None else 'other'
            rec=dict(i=i,ms=ms,rx=b.rx.hex(),time=start)
            if res is not None and res[0]==96 and len(res[1])==12:
                a=b.rx[-18:]
                status='full' if a[-1]==(~sum(a[2:-1])&255) else 'short' if a[-1]==(~sum(a[2:5])&255) else 'bad'
                rec['q']=struct.unpack('<6h',res[1])
            rows.append(dict(**rec,status=status))
            if i>=3 and all('q' not in r for r in rows[-4:]): break
            time.sleep(max(.002,.05-(time.monotonic()-start)))
    finally:
        try:b.exit_lerobot_mode()
        finally:
            b.disconnect()
            out.write_text(json.dumps(dict(rows=rows,tx=b.tx),indent=1))
    print(out,Counter(v['status'] for v in rows),Counter(u[1] for u in b.tx))
    print('samples',rows[:2],rows[-1:])
    print('ranges',[(min(q),max(q)) for q in zip(*(v['q'] for v in rows if 'q' in v))])
if __name__=='__main__':main()

