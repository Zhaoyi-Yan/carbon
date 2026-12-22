"""Offline view of the frozen run and action comparisons."""
from source import OUT, csv, json, output


def table(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def plot(epoch,key,title,unit):
    vals = [float(r[key]) for r in epoch]
    def x(i): return 27+i*405/(len(vals)-1)
    def y(v): return 124-(v-min(vals))*91/(max(vals)-min(vals))
    coords=' '.join(f'{x(i):.2f},{y(v):.2f}' for i,v in enumerate(vals))
    dots = ''.join(f'<circle cx="{x(i)}" cy="{y(v)}" r="{5 if i==6 else 3}"><title>第 {i+1} 轮　{v:.4f}</title></circle>'
                   for i,v in enumerate(vals))
    labels = ''.join(f'<text x="{x(i)}" y="154" text-anchor="middle">{i+1}</text>' for i in range(len(vals)))
    return f"""<div><b>{title}</b><p>{unit}</p><svg viewBox="0 0 460 165" aria-label="{title}">
    <path stroke="#e07837" stroke-dasharray="4 3" d="M{x(6)} 12V136"/>
    <polyline points="{coords}" stroke-width="2" fill="none" stroke="currentColor"/>{dots}{labels}
    </svg><p>第 1 轮 {vals[0]:.4f}　·　第 7 轮 {vals[6]:.4f}　·　第 12 轮 {vals[-1]:.4f}</p></div>"""


text="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Carbon · 价值网络复盘</title><style>
body{font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#173a39;background:#f4f6f4;margin:0 auto;max-width:980px;padding:24px;font-variant-numeric:tabular-nums}
h1{font-size:clamp(22px,4vw,34px);margin:4px 0}h2{font-size:20px;margin:12px 0}p{color:#48625d;font-size:14px;margin:6px 0}
section{background:white;border:1px solid #d7e0db;padding:18px;border-radius:12px;margin:16px 0}
select{font:inherit;border:1px solid #95afa5;padding:6px;background:white;border-radius:6px;color:inherit}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}svg{width:100%;fill:#117469}text{font-size:13px}
th,td{padding:9px;text-align:right;border-bottom:1px solid #e4e9e7;white-space:nowrap}th:first-child,td:first-child{text-align:left}
table{border-collapse:collapse;width:100%;font-size:14px}b{color:#05675e}.scroll{overflow:auto}small{letter-spacing:1px}
@media(max-width:700px){.grid{grid-template-columns:1fr}body{padding:12px}section{padding:12px}}
</style><main><small>CARBON　/　X7 FORWARD　·　离线复核</small><h1>第 6 步的估值，能选对第 20 步的行动吗？</h1>
<p>下表比较同一起点的两条行动分支。推演只看我方视野和两个备选动作。真实局面已知未来六步，仅作诊断。</p>
<section><label for="panel">选择分叉来源　</label><select id="panel"><option value="all">全部 190 组</option>
<option value="x7">X7 跨图</option><option value="g6">G6 经济与运输</option><option value="g9">G9 运输</option>
<option value="g12">G12 清路</option><option value="without_g9">去掉 G9</option></select>
<div class="scroll"><table><thead><tr><th>第 6 步局面</th><th>判对</th><th>判错</th><th>未区分</th><th>平均增益</th><th>比运输估值</th></tr></thead><tbody id="body"></tbody></table></div>
<p>相对始终选择原行动，平均能多取得多少双方现金分差。方向统计排除第 20 步平手的样本。向右滑动可看完整表格。</p></section>
<h2>验证误差在第 7 轮最低</h2><section class="grid">CHARTS</section>
<p>横轴为训练轮次，两张图各自按数值范围显示，越低越好。橙线为所选轮次。此后训练损失仍在下降，验证分数连续 5 轮未改善，触发早停。</p>
<h2>独立测试 · 112 场，96 张图</h2><section>未来 20 步现金差变化的平均绝对误差从假设分差不变的 <b>270.25</b> 降至 <b>200.48</b>。<p>预测第 6 步在途碳随后 5 步的入库差时，零差预测误差为 116.22，网络为 115.16，尚无稳定优势。</p></section></main>
<script>const rows=DATA;const label={sim_cash:'推演 · 现金',sim_bank:'推演 · 现金加预计回款',sim_value:'推演 · 现金加网络估值',real_cash:'真实 · 现金',real_bank:'真实 · 现金加预计回款',real_value:'真实 · 现金加网络估值'};
function fmt(x){return (+x>0?'+':'')+Number(x).toFixed(2)}
const panel=document.getElementById('panel');function paint(){
document.getElementById('body').innerHTML=rows.filter(r=>r.panel===panel.value).map(r=>'<tr><td>'+label[r.method]+'</td><td>'+r.right+'</td><td>'+r.wrong+'</td><td>'+r.abstain+'</td><td><b>'+fmt(r.gain)+'</b></td><td>'+fmt(r.versus_bank)+'</td></tr>').join('')}
panel.onchange=paint;paint();</script></html>"""
curve=table('epochs')
charts=plot(curve,'objective','训练集损失','多任务加权损失')+plot(curve,'val_score','验证集分数','三个目标的标准化绝对误差均值')
output('results.html',text.replace('CHARTS',charts).replace('DATA',json.dumps(table('information'))))
