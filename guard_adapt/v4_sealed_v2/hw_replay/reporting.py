"""Publish registered tables with separate, descriptive histories of both archived runs."""
import json
import tarfile

from ..replay import reporting as previous
from ..runtime import OUT, digest, read
from .amendment import AMENDMENT, ARCHIVE, ARCHIVE_RECEIPT, CHECK, RGB, STRICT_ARCHIVE


def software_comparison(seeds):
    by_queue = {}
    streams = []
    with tarfile.open(ARCHIVE / 'attempt2.tar.gz', 'r|gz') as archive:
        for member in archive:
            name = member.name.removeprefix('./')
            parts = name.split('/')
            base = len(parts) == 3 and parts[0] == 'base' and parts[2].startswith('episode-') and parts[2].endswith('.json')
            stream = len(parts) == 5 and parts[0] == 'streams' and parts[-1] == 'stream.json'
            if not member.isfile() or not (base or stream):
                continue
            with archive.extractfile(member) as fp:
                old = json.load(fp)
            if stream and old['seed'] not in seeds:
                continue
            current = read(OUT / name)
            if base:
                assert old['instance'] == current['instance']
                block = by_queue.setdefault(parts[1], dict(rows=0, software_successes=0, hardware_successes=0,
                                                          success_disagreements=0, step_disagreements=0))
                block['rows'] += 1
                block['software_successes'] += int(old['success'])
                block['hardware_successes'] += int(current['success'])
                block['success_disagreements'] += int(old['success'] != current['success'])
                block['step_disagreements'] += int(old['steps'] != current['steps'])
            else:
                fields = ('method', 'group', 'seed')
                assert all(old[k] == current[k] for k in fields)
                streams.append(dict(**{k: old[k] for k in fields}, software_bill=old['bill'], hardware_bill=current['bill']))
    check = read(CHECK)
    strict = read(STRICT_ARCHIVE / AMENDMENT.name)
    phases = {}
    for label in ('rgb_reset', 'rgb_steps'):
        phases[label] = {}
        for field in RGB:
            metrics = [case[label][field] for case in check['cases'].values()]
            count = sum(m['values_compared'] for m in metrics)
            phases[label][field] = dict(max_abs=max(m['max_abs'] for m in metrics),
                                         mean_abs=sum(m['sum_abs'] for m in metrics) / count, values_compared=count)
    return dict(archive=ARCHIVE.name, archive_sha256=read(ARCHIVE_RECEIPT)['tar_sha256'],
                archive_receipt_sha256=digest(ARCHIVE_RECEIPT), amendment_sha256=digest(AMENDMENT),
                check_sha256=digest(CHECK), compared_base=by_queue, completed_streams=streams,
                hardware_renderers=sorted({hw['gl_renderer'] for hw in check['hardware']}),
                rgb=phases, gpu_admission=check['gpu_admission'],
                strict_failed_cases=strict['failed_cases'], strict_archive_sha256=digest(STRICT_ARCHIVE / AMENDMENT.name),
                state_max_abs=max(max(c['reset_max_abs']['observation/state'], c['state_steps_max_abs']) for c in check['cases'].values()),
                preflight_cases=len(check['cases']), preflight_steps=check['fixed_action_steps'])


def metrics(seeds):
    doc = previous.metrics(seeds)
    doc['attempt2_comparison'] = software_comparison(seeds)
    return doc


def render(doc):
    values = doc['attempt2_comparison']
    renderers = '、'.join(values['hardware_renderers'])
    gpu = values['gpu_admission']
    failed = '、'.join(sorted(values['strict_failed_cases']))
    lines = [previous.render(doc).rstrip(), '', '## 第二次尝试与本轮硬件 EGL 评测', '',
             'Attempt 1 未固定环境构造与重置的随机数，上一节单列其归档记录。Attempt 2 固定了随机数，却改用 llvmpipe 软件光栅化，并设置了 150 GB 共享盘剩余空间门槛。该轮已归档废弃，其账单和结果仅作描述。', '',
             f"首次 NVIDIA 严格预检中，{failed} 未达到重置 RGB 逐字节相等的条件。原失败实测和当时的 BLOCKED 回执保存在 s2_hw_strict_archive/，回执 SHA-256 `{values['strict_archive_sha256']}`。", '',
             f"本轮使用 {renderers}。GPU 0 的共享准入要求空闲显存至少 45,000 MiB，且本用户没有其他计算进程。预检准入快照的空闲显存为 {gpu['free_mib']:,} MiB，其他用户的计算进程有 {len(gpu['other_user_pids'])} 个。共享盘剩余空间下限为 2 GB，评测自身占用上限为 1.5 GB。", '',
             f"本次预检覆盖 {values['preflight_cases']} 个队列，各队列两次冷启动、两次热复用。重置和后续 {values['preflight_steps']} 个固定动作步的物理状态逐比特一致，最大绝对误差为 {values['state_max_abs']:g}。两路 RGB 在重置和后续各步均以 2 个灰度级为容限。", '',
             '| RGB 比较 | 主相机最大绝对误差 | 主相机平均绝对误差 | 腕相机最大绝对误差 | 腕相机平均绝对误差 |',
             '|---|---:|---:|---:|---:|',
             *[f"| {title} | {values['rgb'][phase][RGB[0]]['max_abs']} | {values['rgb'][phase][RGB[0]]['mean_abs']:.9g} | {values['rgb'][phase][RGB[1]]['max_abs']} | {values['rgb'][phase][RGB[1]]['mean_abs']:.9g} |" for phase, title in [('rgb_reset', '重置'), ('rgb_steps', '固定动作 1–10 步')]], '',
             '低偏移折先提交原始求助与费用，再使用更新前权重运行反事实。报告采用反事实部署的成功结果，两个首报时间与时间差保存在逐局回执中。', '',
             f"Attempt 2 归档 SHA-256 `{values['archive_sha256']}`。硬件修订回执 SHA-256 `{values['amendment_sha256']}`。", '',
             '| Base 队列 | 配对局数 | 软件成功 | 硬件成功 | 成败不同 | 步数不同 |', '|---|---:|---:|---:|---:|---:|']
    for name, row in sorted(values['compared_base'].items()):
        lines.append(f"| {name} | {row['rows']} | {row['software_successes']} | {row['hardware_successes']} | {row['success_disagreements']} | {row['step_disagreements']} |")
    lines += ['', '| 已完成的软件流 | 方法 | 种子 | 软件求助 / 人工步 | 硬件求助 / 人工步 |', '|---|---|---:|---:|---:|']
    for entry in values['completed_streams']:
        old, current = entry['software_bill'], entry['hardware_bill']
        lines.append(f"| {entry['group']} | {entry['method']} | {entry['seed']} | {old['calls']} / {old['human_steps']} | {current['calls']} / {current['human_steps']} |")
    return '\n'.join(lines) + '\n'
