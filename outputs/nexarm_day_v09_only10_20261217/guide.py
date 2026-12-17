"""Offline field guide using the exact evaluation plan and baseline images."""
import csv,base64,json
from pathlib import Path
import base as b, cabinet
import cv2
ref=Path('../ood_full_20261214')
records={r['point']:r for r in csv.DictReader((ref/'trials.csv').open(encoding='utf-8-sig'))}
with Path("paired_plan.csv").open(encoding="utf-8-sig") as f:
    plan=[dict(point=r["点位"],trial=int(r["局次"]),model=r["模型"]) for r in csv.DictReader(f)]
cards=[]
for a,d in zip(plan[::2],plan[1::2],strict=True):
    row=next(row for row in b.plan() if row['point']==a['point'])
    p=row["point"]
    assert a["point"]==p==d["point"] and a["model"]!=d["model"]
    path=ref/records[p]['ood_folder']/'frames/front_00000.jpg'
    assert cabinet.cube(cv2.imread(str(path)),row,b.plan())['ok']
    uri='data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode()
    cards.append(f"""<article id="{p}"><header><strong>{p}</strong><small>第 {a['trial']:02}–{d['trial']:02} 局</small></header>
    <svg viewBox="0 0 640 480" role="img" aria-label="{p} 黄块摆位参考"><image width="640" height="480" href="{uri}"/>
    <g fill="none" transform="translate({row['x_px']} {row['y_px']})"><circle r="30" stroke="#113238" stroke-width="10"/><circle r="30" stroke="#67ffcd" stroke-width="5"/></g></svg>
    <header><b>{a['model']} → {d['model']}</b><small>{row['x_px']:.0f}, {row['y_px']:.0f}</small></header></article>""")
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NexArm · DayB2_09 单模型 10 点自主测试</title>
<style>
*{box-sizing:border-box}body{max-width:1480px;margin:0 auto;padding:24px;background:#f0f4f4;color:#15353a;font:16px/1.6 system-ui,sans-serif}
h1{margin:6px 0;font-size:clamp(23px,3vw,34px);line-height:1.32}h2{margin:0;font-size:19px}header{display:flex;align-items:center;justify-content:space-between;gap:6px}
p{margin:8px 0}b,strong,a{color:#006453}small{color:#46626b}strong{font-size:20px}
article,section{background:white;border:1px solid #cbdcd9;border-radius:10px;padding:10px;min-width:0}
section{padding:16px}article:first-child,article:target{outline:2px solid #08846d}
svg{display:block;width:100%;border-radius:5px;margin:5px 0}
.grid,.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:16px 0}
.steps{grid-template-columns:1.15fr 1fr 1fr}aside{border-left:5px solid #c97925;background:#fff1df;color:#663d16;padding:10px 14px}
kbd{display:inline-block;min-width:23px;padding:0 5px;text-align:center;background:#e7f6f2;color:#125845;border:1px solid #9fcfc2;border-radius:5px;font:600 16px/1.55 monospace}
pre{background:#15383d;color:#f0fafa;padding:9px 12px;overflow:auto;font:13px/1.7 ui-monospace,monospace;border-radius:6px}
footer{font-size:14px}li{margin:3px 0}
@media(max-width:1150px){.grid{grid-template-columns:repeat(3,1fr)}.steps{grid-template-columns:1fr 1fr}section:first-child{grid-column:1/-1}}
@media(max-width:700px){body{padding:12px}.grid{grid-template-columns:1fr 1fr;gap:7px}.steps{grid-template-columns:1fr}article{padding:6px}article header{flex-wrap:wrap;font-size:13px}}
@media print{body{font-size:12px;padding:0}.grid{grid-template-columns:repeat(5,1fr)}.steps{grid-template-columns:1fr 1fr 1fr}section:first-child{grid-column:auto}pre{font-size:10px;color:black;white-space:pre-wrap}}
</style>
<header><small>NEXARM　/　OOD 13:42　/　2026.12.15</small><small>DayB2_09 单模型 10 点　·　冻结评估</small></header>
<h1>10 个点位各测一局，全程自主</h1>
<p>按终端顺序摆放。第一对 <b>P01，先 Base 再 DayB2_09</b>。每局都要抽屉全闭、空爪、黄块回到指定点。绿圈标出历史首帧的黄块位置，右下角为 640 × 480 前视图像素坐标。程序切换模型，不连接主臂，不训练。</p>
<aside>按现场规程停机并确认可安全复位后再操作。确认急停可用，工作区无人，抽屉行程和回位路径清空。异常运动或反馈异常按现场急停流程处理，切勿直接回位、靠近或重启。键盘无法代替急停。</aside>
<div class="grid">CARDS</div>
<div class="steps"><section><h2>1　Ubuntu 现场启动</h2>
<pre>cd ~/GuardAdapt
bash outputs/nexarm_day_v09_only10_20261217/run.sh --check</pre>
<p>确认柜体、设备预检通过，核对黄块位置。安全复位后再运行</p>
<pre>bash outputs/nexarm_day_v09_only10_20261217/run.sh --live</pre>
<p>程序自动核验模型和录像。首次按 <kbd>n</kbd> 才会连接从臂，可能启用扭矩。静态反馈和首帧复核通过后倒计时 2 秒执行。核验未通过或先回位时，需重新按 n 才能开局。</p>
</section><section><h2>2　运行和回位</h2>
<p><kbd>n</kbd> 确认复位并清场后单击开始。首帧摆位不符时不启动。每局最多 600 个策略步，监控仅记录，全程无接管，权重固定。</p>
<p><kbd>q</kbd> 全部完成后结束本局，或在需要提前结束时按。需要帮助按 <kbd>h</kbd>，本局会停，不会接管。</p>
<p><kbd>b</kbd> 仅在提示且夹爪空、脱离物体、路径清空时回 Home。不能回位时先按现场停机流程处理。<kbd>x</kbd> 跳过回位，判分后退出，断开可能释放扭矩。</p>
</section><section><h2>3　等待判分提示</h2>
<p><kbd>s</kbd> 按序开目标屉、抓黄块、放入、关好。<kbd>f</kbd> 失败、错序或超时未完成。<kbd>a</kbd> 外部中断，存档后停止，该局待重测。</p>
<p>按 f 后选择首个失败阶段。开屉须拉至能放入黄块。</p>
<p><kbd>1</kbd> 开屉未到位　<kbd>2</kbd> 已开，抓取失败<br><kbd>3</kbd> 放入失败　<kbd>4</kbd> 关屉失败<br><kbd>5</kbd> 错序且未开　<kbd>6</kbd> 错序但已开</p>
<p>需休息，在下一局 n 提示处按 <kbd>x</kbd> 正常退出。按相同指令续跑。故障中止先排查。</p>
</section></div>
<footer>查看成绩用 <code>bash outputs/nexarm_day_v09_only10_20261217/run.sh --score</code>。只按完整配对比较，待配对的单局、失败与中止都有记录。正常退出恢复 Base。参考 <a href="https://www.osha.gov/otm/section-4-safety-hazards/chapter-4">OSHA 机器人系统安全手册</a>。</footer></html>"""
Path('guide.html').write_text(page.replace('CARDS',''.join(cards)))
