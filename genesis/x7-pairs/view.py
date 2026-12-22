"""Small offline comparison of gains and disagreements, loaded only from the completed run."""
from common import *


def read_table(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Carbon · 预测与成对估值</title>
<style>
body{font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#183336;background:#f5f5ef;max-width:950px;padding:26px;margin:auto;font-variant-numeric:tabular-nums}
small{letter-spacing:1.4px;color:#24665a}h1{font-size:clamp(24px,4vw,35px);margin:8px 0}h2{font-size:19px;margin:12px 0}
p{font-size:14px;color:#4a6061}section{border-radius:14px;padding:18px;margin:14px 0;background:white;border:1px solid #d7e0dc}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}td,th{text-align:right;padding:9px;border-bottom:1px solid #e5eae7}
td:first-child,th:first-child{text-align:left}.pos{color:#037254}.neg{color:#ad4624}.scroll{overflow:auto}
select{padding:5px;font:inherit;color:inherit;border:1px solid #adc4c1;background:white;border-radius:6px;max-width:100%}
.track{background:#edf1ee;position:relative;width:100%;height:12px;min-width:125px}
.track:before{content:'';position:absolute;left:50%;height:100%;width:1px;background:#385451}
.track i{height:100%;position:absolute}.n{background:#cb6c47}.p{background:#09785a}
@media(max-width:680px){body{padding:14px}section{padding:10px}}
</style><main>
<small>CARBON　·　X7　/　冻结价值网络</small><h1>第 20 步，哪种方法选得更好？</h1>
<p>对手预测只修正敌方工人行动，成对估值只调整两个方案的排序。所有分支都从相同视野出发，每项用 8 个方向推演 6 步。</p>
<section><label>分叉来源　<select id="source"><option value="crossfit">原 190 组 · 按地图交叉验证</option><option value="external">额外 45 组 · 历史败局</option><option value="without_g9">去掉 G9</option><option>G6</option><option>G9</option><option>G12</option><option>X7</option><option value="seat0">原组 · 0 号位</option><option value="seat1">原组 · 1 号位</option></select></label>
<p id="info"></p><div class="scroll"><table><thead><tr><th>方法</th><th>对 / 错</th><th>平均增益</th><th>相对 A</th><th>差值的 95% 区间</th></tr></thead><tbody id="summary"></tbody></table></div>
<p>平均增益以始终保留原行动为零。右两列按同一分叉比较，按种子整组重抽。区间跨零时，正负方向仍有不确定性。方向统计排除实际平手。</p></section>
<section><h2>改选带来的实际分差</h2>
<label>比较　<select id="contrast"><option value="BD">B → D　改完对手预测再加成对估值</option><option value="AB">A → B　仅改对手预测</option><option value="AC">A → C　仅改成对估值</option><option value="AD">A → D　两项合用</option></select></label>
<p id="counts"></p><div class="scroll"><table><thead><tr><th>组别与编号</th><th>地图种子</th><th>位置</th><th>步数</th><th>相对损益</th><th>差值</th></tr></thead><tbody id="moves"></tbody></table></div></section>
<section><h2>独立回放的六步推演</h2><p>111 场有足够长的取样窗口，覆盖 3,122 个敌方工人观测。首步命中 2,479 → 2,501。到第六步，8 条轨迹中至少一条覆盖真实位置或死亡的比例从 47.66% 变为 47.41%。位置概率误差从 1.0331 变为 1.0350，越低越好。</p></section>
</main><script>
const data=DATA, el=k=>document.getElementById(k);
function fmt(n){return (+n>0?'+':'')+(+n).toFixed(2)}
function color(n){return +n>0?'pos':+n<0?'neg':''}
function refresh(){
const g=el('source').value.toLowerCase(), c=el('contrast').value;
const s=data.actions.filter(r=>r.panel===g&&r.method.length===1), names=['A　冻结版','B　对手预测','C　成对估值','D　两项合用'];
el('info').textContent=s[0].n+' 组分叉　·　'+s[0].maps+' 张地图　·　'+s[0].ties+' 组实际平手';
el('summary').innerHTML=s.map((r,i)=>'<tr><td>'+names[i]+'</td><td>'+r.right+' / '+r.wrong+'</td><td class="'+color(r.gain)+'">'+fmt(r.gain)+'</td><td>'+fmt(r.delta)+'</td><td>'+(i?'['+fmt(r.low)+', '+fmt(r.high)+']':'—')+'</td></tr>').join('');
const choices=data.switches.filter(r=>g===r.panel||(r.fold!=='-1'&&(g==='crossfit'||g==='seat'+r.seat||(g==='without_g9'&&r.panel!=='g9')))).filter(r=>r[c[0]]!==r[c[1]]).sort((a,b)=>Math.abs(b[c])-Math.abs(a[c]));
const max=Math.max(1,...choices.map(r=>Math.abs(r[c])));
el('counts').textContent='共改选 '+choices.length+' 次，改善 '+choices.filter(r=>r[c]>0).length+' 次，变差 '+choices.filter(r=>r[c]<0).length+' 次。按影响绝对值排序。';
el('moves').innerHTML=choices.map(r=>'<tr><td>'+r.panel.toUpperCase()+' #'+r.case+'</td><td>'+r.seed+'</td><td>'+r.seat+'</td><td>'+r.t+'</td><td><div class="track"><i class="'+(r[c]>0?'p':'n')+'" style="width:'+49*Math.abs(r[c])/max+'%;'+(r[c]>0?'left':'right')+':50%"></i></div></td><td class="'+color(r[c])+'">'+fmt(r[c])+'</td></tr>').join('');
}
el('source').onchange=el('contrast').onchange=refresh;refresh();</script></html>"""
output=page.replace('DATA',json.dumps({k:read_table(k) for k in ('actions','switches')},separators=(',',':')))
dest=OUT/'results.html'
if '--verify' in sys.argv:
    assert dest.read_text()==output
else:
    dest.write_text(output)
