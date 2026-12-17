"""Exercise the exact weight-selection path without live hardware."""
import fcntl, json, subprocess, sys
from base import ROOT,need,verify
import frozen as z
import support as s
def main():
    lock=(ROOT/"outputs/nexarm_clean_pairs_20261212/session.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=subprocess.run(["fuser","/dev/nexarm_follower","/dev/nexarm_leader","/dev/cam_third","/dev/cam_wrist"],capture_output=True,text=True)
    need(p.returncode==1 and not p.stderr.strip(),"工位被占用，停止。")
    verify(ROOT/"real_robot/serve_nexarm_pi05.py","de6c7ac433ce07bfb33da88886bae4c4738f0aab4436899b12e5dbba7c050a72")
    z.verify_chain()
    c=z.Client(s.DEFAULT_SERVER_URL)
    before=c.health()
    z.initial(before)
    need(before['update_count']==3 and before['rescue_dirs_count']==3,'服务状态改变，停止。')
    try:
        c.prepare()
        result=z.probe(c,z.plan())
    finally:
        try:
            after=c.restore()
        finally:
            c.close()
    z.verify_chain()
    assert before['infer_count']+20==after['infer_count']
    print(json.dumps(dict(before=before,after=after,probes=result),ensure_ascii=False))
if __name__=="__main__":main()
