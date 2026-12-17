from pathlib import Path
import re
src=Path('../nexarm_u03_eval_20261214/guide.html').read_text()
cards={p:html for html,p in re.findall(r'(<article id="(P\d+)">.*?</article>)',src,re.S)}
header=src.split('<header>')[0].replace('Base 与 U03 自主配对','自主时随时接管').replace('repeat(5,1fr)','repeat(4,1fr)').replace('article:first-child,article:target','article:target')
body="""<header><small>NEXARM　/　OOD 13:42</small><small>ShortB2 · 局间微调</small></header>
<h1>随时 h 接管　g 跟随　r 交还</h1>
<p>每点 3 条，共 12 条。前两轮共 8 条已用于第一版训练。P08 第三条已复核并训练，第二版从 <b>P03 → P05 → P01</b> 续采，自动跳过已采条目。以终端提示为准，每局抽屉全闭，空爪在 Home。绿圈为历史前视图黄块位置。</p>
<aside>按现场规程确认上次停机状态和复位条件，确保急停可用、两臂静止、空爪、路径清空且工作区无人。异常按现场急停流程处理，切勿直接靠近、回位或重启。键盘无法代替急停。</aside>
<div class="grid">"""
for p in ['P08','P03','P05','P01']:
    card=re.sub('第 .*? 局','参考位置',cards[p])
    body+=re.sub('<b>.*?</b>','<b>目标中心</b>',card)
body+='''</div><div class="steps"><section><h2>1　Ubuntu 现场终端</h2>
<pre>cd ~/GuardAdapt
bash outputs/nexarm_short_collect_20261214/run.sh --online --check</pre>
<p>预检和每局首帧会在必要时用四个固定位置校正小幅视角偏移，再核对柜体与黄块位置。画面校正只用于检查摆位，模型和录像使用原始画面。确认预检通过、现场可以启动后</p>
<pre>bash outputs/nexarm_short_collect_20261214/run.sh --online --live</pre>
<p>确认显示最新模型。输入 <kbd>READY</kbd> 回车后会恢复模型、试推理并连接两臂，可能启用扭矩。之后均为单键，等提示再按。<kbd>n</kbd> 进入自主运行。开局前可按 <kbd>d</kbd> 暂跳当前条或 <kbd>x</kbd> 退出，重启续采。</p>
</section><section><h2>2　只纠正需要帮助的动作</h2>
<p><b>不用等报警。</b> 自主运行中发现问题就按 <kbd>h</kbd>，交还后也可以再按。报警仅提醒，仍在正常推进时可以继续观察。等终端提示等待接管、从臂保持后，再对齐主臂姿态和夹爪开度。</p>
<p><kbd>g</kbd> 开始跟随。每次约 45 秒，对齐等待时间不计入。确认夹爪同步，完成纠正、松开把手、退开并确认可交还后按 <kbd>r</kbd>。若未同步，仍在跟随，同步后再按 r。</p>
<p><kbd>q</kbd> 结束本局。跟随超时也会结束，均不自动交还。有效人控段仍可判分。接管前最多 600 步，交还后各段自主合计最多 600 步。</p>
</section><section><h2>3　分别判断纠正和整局</h2>
<p>仅在空爪、已脱离物体且回位路径清空时按 <kbd>b</kbd>。不能回位先按现场流程停机，<kbd>x</kbd> 跳过回位，判分后退出，可能释放扭矩。</p>
<p>按时间顺序判断各段，每局最多采纳一段，其他动作保留原始记录。接管时已有的闭爪不算新抓取。若重新张爪再抓，程序会显示过滤范围。零星重复帧分段排除。只判断保留段，纠正完成且有效按 <kbd>y</kbd>，存疑按 <kbd>n</kbd> 看下一段或留档。无有效窗口、反馈异常或未同步等情况会显示原因。</p>
<p>另判整局。按序完成按 <kbd>s</kbd>，未完成按 <kbd>f</kbd>，外部中止按 <kbd>a</kbd>。</p>
<p><b>局间微调</b>　已回 Home、场地清空，确认是有效开屉纠正且出现训练提示后，按 <kbd>u</kbd> 在最新模型上训练 10 步。<kbd>k</kbd> 只采纳，后续也不加入训练池。人工开屉有效而后续失败可以按 y、f，再单独决定。请等待新版本核验完成。</p></section></div>
<footer>缺少 --online 时只采集。进度用 <code>bash outputs/nexarm_short_collect_20261214/run.sh --score</code>。参考 <a href="https://www.osha.gov/otm/section-4-safety-hazards/chapter-4">OSHA 机器人系统安全手册</a>。</footer></html>'''
assert body.count('<article')==4 and 'U03' not in re.sub('<[^>]*>','',body)
Path('guide.html').write_text(header+body)
