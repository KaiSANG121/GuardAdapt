"""Export a self-contained local report from the offline CSV files."""
import csv,json,pathlib
D=pathlib.Path(__file__).resolve().parent
def csvrows(s):return list(csv.DictReader((D/(s+'.csv')).open()))
data={s:csvrows(s) for s in ['metrics','episodes','updates','latency','paired','expert_motion']}
html="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NexArm | 4060 Ti 局间微调</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#152f38;font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1150px,94vw);margin:40px auto}h1{font-size:clamp(24px,3.8vw,38px);margin:0;line-height:1.4}small,.muted,footer{color:#526671;font-size:13px}
h2{font-size:19px;margin:0 0 8px}p{margin:6px 0 10px}.eyebrow{font-size:12px;letter-spacing:2px;font-weight:700;color:#176452}.section{margin:18px 0;background:white;border:1px solid #d7e0de;padding:22px;border-radius:14px}
#lat{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin:17px 0 10px}.card{padding:10px 15px;border-radius:8px;background:#f4f6f7;border-left:5px solid #96a5ae}.card.fast{background:#eaf6ef;border-color:#10846f}.big{font-size:30px;font-weight:700}
button,select{font:inherit;color:inherit;background:#fff;padding:6px 15px;border-radius:8px;cursor:pointer;border:1px solid #bdcfc9}
button[aria-pressed=true]{background:#163c45;color:white;border-color:#163c45}button:focus-visible,select:focus-visible{outline:3px solid #a85826}.line{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
.hscroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}td,th{text-align:right;padding:10px 12px;border-bottom:1px solid #e5eae8}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#526671}td:first-child{font-weight:600}td span{display:block;font-size:12px}tr:hover{background:#f4f8f6}.pos{color:#a44b25}.neg{color:#08785c}
.bars{display:grid;grid-template-columns:85px 1fr 68px;column-gap:12px;align-items:center;row-gap:7px;margin:16px 0}.band{display:block;position:relative;width:100%;height:22px;background:linear-gradient(90deg,#f5f8f7 49.85%,#849896 49.85%,#849896 50.15%,#f5f8f7 50.15%)}.bar{position:absolute;top:3px;height:16px;border-radius:3px}.v{text-align:right}footer{margin:18px auto}a{color:#106651}
@media(max-width:800px){.section{padding:14px}#lat{grid-template-columns:repeat(2,1fr)}.big{font-size:25px}main{margin:20px auto}td,th{padding:8px}}
</style><main>
<div class="eyebrow">GUARDADAPT　/　NEXARM　/　2026.12.12</div>
<h1>每次更新需要多久，动作改善了吗？</h1>
<p>RTX 4060 Ti 16 GB　·　Arm C + VelAnc　·　7 条训练纠正　·　10 条留出纠正　·　26 次实测更新</p>
<div class="section">
<h2>① 从调用微调到新权重首次输出</h2><div id="lat"></div><small>显示每组均值。绿色表示该组所有更新均在 20 秒内完成。计入合并、保存和首次无监控推理，未计入网络、真机复位和首次加载基座。四组累计训练量接近。</small>
</div>
<div class="section">
<div class="line"><h2>② 同一批观测与采样噪声下的动作</h2><div><button id="end" aria-pressed="true">最后一次</button> <button id="start" aria-pressed="false">首次更新</button></div></div>
<p class="muted" id="note"></p><div class="hscroll"><table><thead><tr><th>检查点</th><th>Shift 臂误差</th><th>夹爪误差</th><th>臂二阶差分</th><th>跨块跳变</th><th>Clean 臂误差</th><th>Clean 臂漂移</th></tr></thead><tbody id="score"></tbody></table></div>
<p class="muted">单位均为编码器 ticks。小字为相对 Base 的差值。前四项基于 Shift 留出纠正，二阶差分沿用历史防抖实验口径，反映预测的短时波动，跨块跳变为 3 步平滑前的首步变化。Clean 误差来自 50 条原始示范的非锚点窗口，漂移为在 8 条旧 Clean 自主成功轨迹上与 Base 输出的绝对差。均为离线代理指标。</p>
</div>
<div class="section">
<div class="line"><h2>③ 每条留出轨迹的变化</h2><div><select id="model" aria-label="选择检查点"></select> <select id="metric" aria-label="选择指标">
<option value="arm_mae">机械臂误差</option><option value="grip_mae">夹爪误差</option><option value="second_diff">块内二阶差分</option><option value="jerk3">块内三阶差分</option><option value="jump">跨块跳变</option><option value="jump_blend3">平滑后跨块跳变</option></select></div></div>
<p id="estimate"></p>
<div id="bars" class="bars"></div>
<p class="muted">每行是一条独立录像。向左为数值低于 Base，向右为高于 Base。GA 和 Clutch 来自不同接管轮次。区间由 10 条录像配对重采样得出，未覆盖重新训练或更换操作员产生的波动。抖动越低也可能意味着动作更少。</p></div>
<footer>基于录制的双视角和关节状态，固定两组采样噪声，预测未来 20 步，比较前 10 步。未在机械臂执行预测动作。<a href="updates.csv">各次计时</a>　<a href="metrics.csv">汇总指标</a>　<a href="paired.csv">配对差值</a>　<a href="episodes.csv">逐局明细</a></footer></main>
<script>
const d=__JSON__,el=x=>document.getElementById(x),num=x=>Number(x).toFixed(2),delta=x=>(x>0?'+':'')+num(x);
const mv=(s,g,k)=>+d.metrics.find(z=>z.tag===s&&z.domain===g)[k];
el('lat').innerHTML=d.latency.map(a=>'<div class="card '+(a.count===a.under20?'fast':'')+'"><b>'+a.group+'　'+a.steps+' 步 × '+a.count+'</b><div class="big">'+num(a.through_first_mean)+' s</div><small>'+a.under20+' / '+a.count+' 次达标 · 最慢 '+num(a.slowest)+' s</small></div>').join('');
const opts=['Base','A01','B05','C08','D12','B01','C01','D01','C07','D11'].filter(v=>d.metrics.some(k=>k.tag===v));
el('model').innerHTML=opts.slice(1).map(v=>'<option>'+v+'</option>').join('');
function score(first){
 el('start').setAttribute('aria-pressed',first);el('end').setAttribute('aria-pressed',!first);
 el('note').textContent=first?'首次可用人工帧数分别为 A 2967、B 593、C 371、D 247。曝光量不同，各组分别与 Base 对照。':'最后一次均已接收同一批 2967 个人工动作。A、B 总计 50 个优化步，C、D 总计 48 步。';
 const list=first?['Base','A01','B01','C01','D01']:['Base','A01','B05','C08','D12'];
 el('score').innerHTML=list.filter(x=>opts.includes(x)).map(tag=>'<tr><td>'+tag+'</td>'+['arm_mae','grip_mae','second_diff','jump','arm_mae','arm_vs_base'].map((k,i)=>{
 let g=i===5?'CleanReplay':(i===4?'CleanDemo':'Shift');let v=mv(tag,g,k),diff=v-mv('Base',g,k);
 return '<td>'+num(v)+(tag==='Base'||i===5?'':'<span class="'+(diff>0?'pos':'neg')+'">'+delta(diff)+'</span>')+'</td>'}).join('')+'</tr>').join('');
 let choice=first?'C01':'C08';el('model').value=opts.includes(choice)?choice:opts[1];bars()
}
function bars(){
 let m=el('model').value,k=el('metric').value;
 let rows=d.episodes.filter(r=>r.tag===m&&r.domain==='Shift');
 let dat=rows.map(r=> +r[k]-d.episodes.find(t=>t.tag==='Base'&&t.episode===r.episode)[k]);
 let max=Math.max(...dat.map(x=>Math.abs(x)),0.0001);
 let r=d.paired.find(r=>r.tag===m&&r.domain==='Shift'&&r.metric===k&&r.ref==='Base');
 if(!r)return;
 el('estimate').textContent='平均差 '+delta(+r.delta)+' ticks，95% 配对区间 ['+delta(+r.ci_low)+', '+delta(+r.ci_high)+']，'+r.lower+'/10 条低于 Base。';
 el('bars').innerHTML=dat.map((v,i)=>{let w=49*Math.abs(v)/max;return '<div>'+(i<7?'GA':'Clutch')+' '+rows[i].episode.split('_ep')[1].slice(0,2)+'</div><div class="band"><span class="bar" style="width:'+w+'%;left:'+(v<0?50-w:50)+'%;background:'+(v<0?'#148168':'#c57748')+'"></span></div><div class="v">'+delta(v)+'</div>'}).join('')
}
el('model').onchange=el('metric').onchange=bars;el('start').onclick=()=>score(true);el('end').onclick=()=>score(false);score(false);
</script></html>"""
(D/'dashboard.html').write_text(html.replace('__JSON__',json.dumps(data,ensure_ascii=False)))

