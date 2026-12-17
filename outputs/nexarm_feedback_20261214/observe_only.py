"""Idle follower CMD96 audit only. No mode, motion, torque or servo parameter commands."""
import serial,time,struct,os,subprocess,fcntl,datetime,json
from pathlib import Path
from collections import Counter
p='/dev/nexarm_follower'
assert os.path.samefile(p,'/dev/serial/by-path/pci-0000:00:14.0-usb-0:1:1.0-port0')
with open('outputs/nexarm_clean_pairs_20261212/session.lock','r') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=subprocess.run(['fuser',p,'/dev/nexarm_leader','/dev/cam_third','/dev/cam_wrist'],capture_output=True)
    if c.returncode!=1 or c.stderr.strip():raise SystemExit("busy")
    request=bytes.fromhex('ffffff02609e')
    packets=[]
    port=serial.Serial(port=None,baudrate=1000000,timeout=.12,write_timeout=.05,exclusive=True)
    port.dtr=False
    port.rts=False
    port.port=p
    try:
        port.open()
        time.sleep(.55)
        for i in range(120):
            t=time.monotonic()
            port.reset_input_buffer()
            port.write(request)
            a=port.read(18)
            status='no_response' if not a else 'other'
            row={'index':i,'time':datetime.datetime.now().astimezone().isoformat(),'rx':a.hex(),'ms':round((time.monotonic()-t)*1000,2)}
            if len(a)==18 and a[:5]==bytes.fromhex("ffffff0e60"):
                row['pos']=struct.unpack('<6h',a[5:-1])
                status='full' if a[-1]==(~sum(a[2:-1])&255) else 'short' if a[-1]==(~sum(a[2:5])&255) else 'bad'
            row['status']=status
            packets.append(row)
            if i>=4 and all(z['status']=='no_response' for z in packets[-5:]):break
            time.sleep(max(0,.05-(time.monotonic()-t)))
    finally:port.close()
    out=Path(__file__).parent/('cmd96_'+datetime.datetime.now().strftime('%H%M%S')+'.json')
    out.write_text(json.dumps(packets,indent=1))
    print(out,Counter(z['status'] for z in packets))
    print(packets[0],packets[-1])
    print('ranges',[(min(q),max(q)) for q in zip(*(v['pos'] for v in packets if 'pos' in v))])

