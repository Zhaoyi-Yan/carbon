"""Offline viewer of all archived comparisons."""
from audit_mix import rows
from tactics import *
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>战术多样化与风险 · Carbon</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:26px;max-width:980px;color:#183331;background:#f5f6f1;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(24px,4vw,36px);margin:4px 0}small{color:#17695d;letter-spacing:1.4px}h2{font-size:20px;margin:6px 0}
p{font-size:14px;color:#4a6561;margin:6px 0}section{padding:18px;background:white;border-radius:10px;border:1px solid #d7e0db;margin:14px 0}
select{font:inherit;background:#fcfdf9;border-radius:6px;padding:7px;max-width:100%;border:1px solid #97b3af;color:inherit}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:7px;border-bottom:1px solid #ebede8}
th:first-child,td:first-child{text-align:left}.pos{color:#04735c}.neg{color:#ab4021}.bar{position:relative;background:#eef0eb;height:10px;min-width:110px;border-radius:2px}.bar i{display:block;height:100%;background:#0d7562}.bar span{width:2px;background:#ba672f;position:absolute;top:-2px;height:14px}.badges{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:14px}.badge{background:#f4f7f3;padding:10px;border-radius:5px;font-size:13px}.badge b{display:block;font-size:20px}
@media(max-width:640px){body{padding:13px}section{padding:12px}.badges{grid-template-columns:1fr 1fr}}
</style>
<main><small>CARBON　/　X7 MIX　·　冻结估值实验</small><h1>推演的路线更多，行动选得更好吗？</h1>
<p>400 张地图上，第 6 步落点覆盖率从 48.71% 升到 54.07%。最可能落点从猜对 966 次变为 965 次，总计 3,695 次。</p>
<section><h2>第 20 步的行动收益</h2>
<label>分叉组　<select id="panel"><option value="main">原有 190 组</option><option value="external">历史败局 45 组</option><option value="g14">G14 补充 13 组</option><option value="without_g9">原组去掉 G9</option><option value="seat0">原组 0 号位</option><option value="seat1">原组 1 号位</option></select></label>
<div class="scroll"><table><thead><tr><th>方法</th><th>判对 / 判错</th><th>平均增益</th><th>比 A 多得</th><th>差值的 95% 区间</th></tr></thead><tbody id="summary"></tbody></table></div>
<p>平均增益相对于始终保留原行动。区间按地图成组重抽。平手不计入方向对错。固定概率一行复用 B 的八条路线。</p></section>
<section><h2>逐次检查风险项如何改变决策</h2>
<label>起点　<select id="which"></select></label><p id="info"></p>
<div class="badges" id="scores"></div><p id="advice"></p>
<div class="scroll"><table><thead><tr><th>对手偏好</th><th>初始</th><th>更新后</th><th>概率变化</th><th>预计原分差</th><th>预计备选分差</th><th>备选改善</th></tr></thead><tbody id="paths"></tbody></table></div>
<p>橙线为初始概率，绿色条为更新后的概率。每条路线给出第 6 步的推演现金差，加冻结网络预测的后 14 步变化。两项合用时，对两个动作分别计算最差 25% 概率质量的平均分差，再给它 25% 权重。</p></section></main>
<script>const data=DATA,el=k=>document.getElementById(k);
const fmt=n=>(n>0?'+':'')+Number(n).toFixed(2),sign=n=>+n>0?'pos':+n<0?'neg':'',pct=n=>(n*100).toFixed(1)+'%';
const label={A:'A　原推演',B:'B　多战术动态概率',C:'C　原推演加风险',D:'D　多战术加风险',static:'多战术固定概率'};
const styles=['原策略 1','原策略 2','优先回库','继续采碳','截击重车','贴库封锁','争树','清路与避险'];
function paint(){
 const i=+el('which').value,r=data.attribution[i],a=data.scenarios.slice(i*8,i*8+8);
 el('info').textContent='种子 '+r.seed+'　·　'+r.side+' 号位　·　第 '+r.t+' 步';
 el('scores').innerHTML=['static','dynamic','combined','actual'].map((k,j)=>'<div class="badge">'+['固定概率','B 动态概率','D 再加风险','真实改善'][j]+'<b class="'+sign(r[k])+'">'+fmt(r[k])+'</b></div>').join('');
 el('advice').textContent='正数选备选行动，非正数保留原行动。风险项让估值差变化 '+fmt(r.risk_shift)+'，'+(r.risk_gain==0?'实收未变。':'实际得失 '+fmt(r.risk_gain)+'。');
 el('paths').innerHTML=a.map((x,j)=>'<tr><td>'+styles[j]+'</td><td>'+pct(data.initial[j])+'</td><td>'+pct(x.weight)+'</td><td><div class="bar"><i style="width:'+pct(x.weight)+'"></i><span style="left:'+pct(data.initial[j])+'"></span></div></td><td>'+fmt(x.mixed0)+'</td><td>'+fmt(x.mixed1)+'</td><td class="'+sign(x.mixed1-x.mixed0)+'">'+fmt(x.mixed1-x.mixed0)+'</td></tr>').join('');
}
function group(){
 const g=el('panel').value;
 el('summary').innerHTML=data.actions.filter(r=>r.panel===g).map(r=>'<tr><td>'+label[r.method]+'</td><td>'+r.right+' / '+r.wrong+'</td><td class="'+sign(r.mean)+'">'+fmt(r.mean)+'</td><td>'+fmt(r.vs_A)+'</td><td>'+(r.method==='A'?'—':'['+fmt(r.low)+', '+fmt(r.high)+']')+'</td></tr>').join('');
 const list=data.attribution.map((r,i)=>({...r,i})).filter(r=>g===r.panel||(!['external','g14'].includes(r.panel)&&(g==='main'||g==='seat'+r.side||(g==='without_g9'&&r.panel!=='g9')))).sort((a,b)=>Math.abs(b.risk_gain)-Math.abs(a.risk_gain));
 el('which').replaceChildren(...list.map(r=>new Option(r.panel.toUpperCase()+' #'+r.case+'　'+r.seed+(+r.risk_gain?'　改选 '+fmt(r.risk_gain):''),r.i)));
 paint();
}
el('which').onchange=paint;el('panel').onchange=group;group();</script></html>"""
data={k:rows(k) for k in ('actions','attribution','scenarios')}
data['initial']=PRIOR.tolist()
out=page.replace('DATA',json.dumps(data,separators=(',',':')))
f=OUT/'results.html'
if '--verify' in sys.argv:
    assert f.read_text()==out
else:
    f.write_text(out)
