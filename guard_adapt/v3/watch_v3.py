"""Read-only GPU monitoring; only guarded retries of the existing resident driver."""
from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import traceback
from zoneinfo import ZoneInfo

from guard_adapt.v3.inventory_v3 import OUT, ROOT, V3, atomic, bytes_used, write

ZONE = ZoneInfo('Asia/Taipei')
JOURNAL = OUT/'watch_state.json'
STAGES = ('invariants','latency','cpu_audit','recipe','initial_states','matrix','forgetting','transfer','sanity')
WATCH_INTERVAL = 45
MAX_STAGE, MAX_CLASS, MAX_RUN = 3, 2, 12


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_time(t):
    return dt.datetime.fromtimestamp(t,ZONE).isoformat(timespec='seconds')


def morning(start):
    then = dt.datetime.fromtimestamp(start,ZONE)
    target = then.replace(hour=8,minute=0,second=0,microsecond=0)
    if target <= then:
        target += dt.timedelta(days=1)
    return target.timestamp()


def pid_identity(pid):
    path = Path('/proc')/str(pid)
    try:
        stat = (path/'stat').read_text().rsplit(')',1)[1].split()
        cmd = (path/'cmdline').read_bytes().split(b'\0')
        if stat[0] == 'Z' or b'guard_adapt.v3.driver_v3' not in cmd:
            return None
        return [pid,int(stat[19]),Path('/proc/sys/kernel/random/boot_id').read_text().strip()]
    except (FileNotFoundError,ProcessLookupError):
        return None


def emit(event, **data):
    item = dict(event=event, time=local_time(time.time()), **data)
    line = json.dumps(item,ensure_ascii=False)
    with (OUT/'watch_events.jsonl').open('a') as f:
        f.write(line+'\n')
        f.flush()
        os.fsync(f.fileno())
    print(line,flush=True)


def safety(j):
    directory = V3/'sealed_manifests'
    lock = (directory/'sha256.json').read_bytes()
    files = {'splits_v2.json': ROOT/'outputs/p2c_gate_a/phase0/splits_v2.json',
             'noise_sealed.json': directory/'noise_sealed.json','sanity_sealed.json': directory/'sanity_sealed.json'}
    locked = json.loads(lock)
    hash_ok = digest(lock) == j['manifest_lock_sha256'] and set(files)==set(locked)
    if hash_ok:
        hash_ok = all(digest(path.read_bytes())==locked[name] for name,path in files.items())
    denial_log = OUT/'seal_denials.jsonl'
    denied = len(denial_log.read_bytes().splitlines()) if denial_log.exists() else 0
    size = bytes_used()
    audit = read(OUT/'protected_audit.json',{})
    valid = hash_ok and denied==0 and size < 5_000_000_000 and audit.get('differences')==0
    return dict(valid=valid, manifests_intact=hash_ok, sealed_hits=denied, allocated_bytes=size,
                filesystem_free_bytes=shutil.disk_usage(OUT).free,
                protected_last_differences=audit.get('differences'), protected_last_checked=audit.get('checked_epoch'))


def transient(trace):
    # The final exception is authoritative. A previous OOM must not license retry
    # of a subsequent failed assertion, malformed checkpoint or sealed input.
    lines=[line.strip() for line in trace.splitlines() if line.strip()]
    last = lines[-1] if lines else ''
    if re.match(r'(?:[\w.]*OutOfMemoryError:|RuntimeError: CUDA (?:error: )?out of memory)',last,re.I):
        return 'oom'
    if re.match(r'(?:[\w.]*TimeoutExpired:|(?:TimeoutError|socket.timeout): (?:timed out|\[Errno 110\]))',last):
        return 'timeout'
    if re.match(r'(?:(?:BrokenPipeError|ConnectionResetError|ConnectionAbortedError):|RuntimeError: Simulator process stopped, exit code)',last):
        return 'simulator_transport'
    if last == 'EOFError' and ('multiprocessing/connection.py' in trace or 'transport.py' in trace):
        return 'simulator_transport'
    if re.match(r'(?:BlockingIOError|OSError): \[Errno (?:11|24)\]',last):
        return 'resource_unavailable'
    return None


def retry_ticket(event, j, kind, now):
    stage=event['current']
    key=f"{stage}@{event['epoch']}"
    history=j['attempts']
    if any(r['key']==key for r in history):
        return 'already_issued'
    similar=[r for r in history if r['stage']==stage]
    n=sum(r['kind']==kind for r in similar)
    if len(history)>=MAX_RUN or len(similar)>=MAX_STAGE or n>=MAX_CLASS:
        return 'retry_limit'
    delay=(75 if kind=='oom' else 45)*2**n
    if now-event['epoch']<delay:
        return 'backoff'
    if (OUT/'retry.json').exists():
        return 'existing_ticket'
    # Hard-link a flushed file so a concurrently issued operator ticket wins.
    target = OUT/'retry.json'
    with tempfile.NamedTemporaryFile(dir=OUT,prefix='.watch-ticket-',delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(b'[]\n'); f.flush(); os.fsync(f.fileno())
            latest=read(OUT/'status.json',{})
            if latest != event or pid_identity(event['pid'])!=j['identity']:
                return 'worker_advanced'
            entry=dict(key=key, stage=stage, kind=kind, epoch=now, inode=temp.stat().st_ino,
                       reason=event.get('details',{}).get('reason','').splitlines()[-1][:600])
            # Journal first to bound retries even if the supervisor loses power
            # between publishing the ticket and recording consumption.
            history.append(entry)
            write(JOURNAL,j)
            try:
                os.link(temp,target)
            except FileExistsError:
                history.remove(entry)
                write(JOURNAL,j)
                return 'existing_ticket'
            dirfd=os.open(OUT,os.O_RDONLY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
            emit('retry_existing_resident',**entry)
            return 'ticket_issued'
        finally:
            temp.unlink(missing_ok=True)


def morning_ledger():
    rows=[]
    for folder in sorted((OUT/'cells').glob('*/*')):
        if not folder.is_dir():
            continue
        records=[read(p) for p in sorted(folder.glob('stream-*.json'))]
        cells={p.parent.name:read(p).get('status','未知') for p in sorted(folder.glob('k*/cell.json'))}
        holdouts={}
        for scope in sorted(folder.glob('k*/*')):
            if scope.name in ('main','clean') and scope.is_dir():
                holdouts[str(scope.relative_to(folder))]=sum(1 for _ in scope.glob('episode-*.json'))
        if records or cells or holdouts:
            rows.append(dict(group=folder.parent.name,arm=folder.name,new_stream_episodes=len(records),
                             new_updates=sum(bool(r.get('effective_update')) for r in records),
                             new_human_calls=sum(bool(r.get('called')) for r in records),
                             new_human_steps=sum(r.get('human_steps',0) for r in records),
                             cell_status=cells,new_holdout_receipts=holdouts))
    return rows


def snapshot(j, stages, status, *, at_morning=False):
    from guard_adapt.v3.report_v3 import report
    stem = 'MORNING_0800' if at_morning else 'LATEST_STAGE'
    try:
        payload = report(final=False,destination=stem)
    except Exception as exc:
        if not at_morning:
            raise
        # A newly committed experimental schema must not postpone the 08:00
        # handoff. Keep the actual raw metrics and pinpoint the rendering error.
        error=f'{type(exc).__name__}: {exc}'
        parts={p.stem:read(p) for p in sorted(OUT.glob('part*.json'))}
        payload=dict(final=False,status='IN_PROGRESS',report_time=local_time(time.time()),
                     render_error=error,parts=parts,safety={'protected':read(OUT/'protected_audit.json')})
        rows=['# 截点已保存的实验结果','',f'完整表格渲染发生错误 `{error}`。各项原始数据已保存在同名指标文件中。','',
              '| 指标文件 | 最新记录状态 |','|---|---|']
        rows.extend(f"| `{name}.json` | {part.get('status','原始记录')} |" for name,part in parts.items())
        atomic(OUT/(stem+'.md'),('\n'.join(rows)+'\n').encode())
        emit('morning_detail_fallback',reason=error)
    assert not payload['final']
    if at_morning:
        path=OUT/(stem+'.md')
        stage_list='、'.join(stages) or '无'
        details=json.dumps(status.get('details',{}),ensure_ascii=False)[:2000]
        progress=(f'# GuardAdapt v3.1 台北时间 08:00 验收进度\n\n'
                  f"截点 {local_time(j['morning_epoch'])}。采样时间 {payload['report_time']}。\n\n"
                  f"已提交阶段 {stage_list}。常驻 PID {j['pid']}。当前阶段 `{status.get('current')}`，"
                  f"最近事件 `{status.get('event')}`。\n\n最近一个子单元记录 `{details}`。\n\n")
        ledger=morning_ledger()
        counts="| 偏移 | 实验臂 | 新流局数 | 新有效更新 | 新求助 | 新人工步数 | K 结果状态 | 新留出局回执 |\n|---|---|---:|---:|---:|---:|---|---|\n"
        for r in ledger:
            cells='、'.join(f"{k} {v}" for k,v in r['cell_status'].items()) or '待提交'
            receipts='、'.join(f"{k} {v}" for k,v in r['new_holdout_receipts'].items()) or '0'
            counts+=f"| {r['group']} | {r['arm']} | {r['new_stream_episodes']} | {r['new_updates']} | {r['new_human_calls']} | {r['new_human_steps']} | {cells} | {receipts} |\n"
        if ledger:
            progress+='本轮已落盘的逐局回执如下。复用的历史局与历史 K 在后续正式对照表中列示。\n\n'+counts+'\n'
        watcher=read(OUT/'watch_status.json',{})
        progress+=f"监护状态 `{watcher.get('mode')}`。整晚已自动重试 {len(j['attempts'])} 次。最近一次保护资产复核时间为 {local_time(payload['safety']['protected']['checked_epoch'])}。\n\n"
        payload['morning_checkpoint']={'target':local_time(j['morning_epoch']),'watcher':watcher,
                                       'active_stage':status,'newly_observed_cells':ledger}
        write(OUT/(stem+'_metrics.json'),payload)
        atomic(path,progress.encode()+path.read_bytes())
    emit('morning_snapshot' if at_morning else 'stage_snapshot',destination=stem,committed=stages)


def final_available(stages):
    if tuple(stages)!=STAGES or not (OUT/'OVERNIGHT_V3_SUMMARY.md').is_file():
        return False
    audit=read(OUT/'protected_audit.json',{})
    last=max(read(OUT/'stages'/f'{s}.json')['finished_epoch'] for s in stages)
    metrics=read(OUT/'overnight_v3_metrics.json',{})
    markdown=(OUT/'OVERNIGHT_V3_SUMMARY.md').read_text()
    report_audit=metrics.get('safety',{}).get('protected',{})
    return (metrics.get('report_time','missing') in markdown and '**最终状态 ' in markdown
            and metrics.get('final') is True and audit.get('checked_epoch',0)>=last
            and set(metrics.get('committed_stages',{}))==set(stages)
            and last <= report_audit.get('checked_epoch',0) <= audit.get('checked_epoch',0))


def tick(j):
    now=time.time()
    event=read(OUT/'status.json',{})
    stages=[s for s in STAGES if (OUT/'stages'/f'{s}.json').is_file()]
    checks=safety(j)
    identity_ok=(pid_identity(j['pid'])==j['identity'] and read(OUT/'resident.json',{}).get('pid')==j['pid'])
    info={'resident_pid':j['pid'], 'identity_ok':identity_ok,'driver_stage':event.get('current'),
          'driver_event':event.get('event'),'driver_last_progress':local_time(event.get('epoch',now)),
          'driver_progress_age_s':round(now-event.get('epoch',now)), 'safety':checks,'committed_stages':stages,
          'retry_count':len(j['attempts']), 'morning_target':local_time(j['morning_epoch'])}
    final=final_available(stages)
    if final:
        mode='final_present'
    elif not checks['valid']:
        mode='safety_interlock'
    elif not identity_ok:
        mode='resident_lost_or_replaced'
    elif event.get('event')=='stage_needs_repair':
        reason=event.get('details',{}).get('reason','')
        kind=transient(reason)
        info['failure']=reason[-5000:]
        mode=retry_ticket(event,j,kind,now) if kind else 'requires_repair'
    elif info['driver_progress_age_s']>30*60:
        mode='no_committed_progress_30m'
    else:
        mode='watching'
    pending=OUT/'retry.json'
    if pending.exists():
        try:
            st=pending.stat()
            if now-st.st_mtime>180:
                info['stale_ticket']={'inode':st.st_ino,'age_s':round(now-st.st_mtime),'worker_event':event.get('event')}
        except FileNotFoundError:
            pass
    if mode!=j.get('mode'):
        emit('watch_mode',mode=mode, stage=event.get('current'), reason=info.get('failure','')[-650:])
        j['mode']=mode
        write(JOURNAL,j)
    info.update(watch_pid=os.getpid(), heartbeat=local_time(now),mode=mode,retry_count=len(j['attempts']))
    write(OUT/'watch_status.json',info)
    if final:
        return True
    if now>=j['morning_epoch'] and not j.get('morning_written'):
        snapshot(j,stages,event,at_morning=True)
        j['morning_written']=local_time(now)
        write(JOURNAL,j)
    if stages != j.get('rendered_stages'):
        snapshot(j,stages,event)
        j['rendered_stages']=stages
        write(JOURNAL,j)
    return False


def main():
    lock=(OUT/'watch.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    resident=read(OUT/'resident.json')
    j=read(JOURNAL)
    if not j:
        identity=pid_identity(resident['pid'])
        if identity is None:
            raise RuntimeError('Resident identity could not be verified at watcher startup')
        start=read(OUT/'protected_audit.json')['start_epoch']
        j=dict(pid=resident['pid'], identity=identity, attempts=[], morning_epoch=morning(start),
               manifest_lock_sha256=digest((V3/'sealed_manifests/sha256.json').read_bytes()))
        write(JOURNAL,j)
    emit('watch_started',watch_pid=os.getpid(),resident_pid=j['pid'],target=local_time(j['morning_epoch']))
    previous_error=''
    while True:
        try:
            if tick(j):
                return
            previous_error=''
        except Exception as exc:
            err=f'{type(exc).__name__}: {exc}'
            if err!=previous_error:
                emit('watch_error',trace=traceback.format_exc()[-6000:])
            previous_error=err
            write(OUT/'watch_status.json',dict(mode='watch_error',error=err,heartbeat=local_time(time.time()),
                                              resident_pid=j['pid'],watch_pid=os.getpid()))
        remain=j['morning_epoch']-time.time()
        time.sleep(max(1,min(WATCH_INTERVAL,remain)) if remain>0 else WATCH_INTERVAL)


if __name__=='__main__':
    main()
