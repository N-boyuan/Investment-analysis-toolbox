"""生成离线对比报告。用法为 python quant/compare.py，可选 --universe 200。"""
import argparse
import csv
from html import escape
import json
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]/'workspace'/'quant'
COLORS = {'AlphaGen':'#7751b6','MASTER':'#c36a20','Kronos':'#08766f','HIST':'#3664c8','同池等权':'#6f7b85'}
MODELS = {
    'AlphaGen': ('https://github.com/ICT-FinD-Lab/alphagen','公式挖掘','本地策略梯度搜索因子组合，用训练期内的验证段筛选，再用岭回归定权。'),
    'MASTER': ('https://github.com/SJTU-DMTai/MASTER','市场与个股','轻量实现，以市场涨跌、波动、上涨广度、成交额和趋势调节特征，先做时间注意力再做股票间注意力。'),
    'Kronos': ('https://huggingface.co/NeoQuasar/Kronos-mini','日 K 表征','冻结官方模型与分词器，将每只股票 16 日的量价序列编码成本地排序层的输入。'),
    'HIST': ('https://github.com/Wentao-Xu/HIST','行业与隐含关联','轻量实现，按计入日期匹配申万三级，叠加收益特征中学到的隐含关联与个股残差。')
}


def pct(v):
    return '—' if v is None else f'{v:+.2%}'


def dot(name):
    return f'<i style="background:{COLORS[name]}"></i>{name}'


def row(values):
    return '<tr>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>'


def table(titles,rows):
    labels = ''.join(f'<th>{v}</th>' for v in titles)
    return f'<div class="scroll"><table><thead><tr>{labels}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def report(n):
    results = []
    curves = {}
    common = dates = None
    for name in MODELS:
        folder = HOME/name/f'n{n}'
        data = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if data['name']!=name or data['pool']!=n:
            raise ValueError('工具名称或样本数量不一致')
        nav = read(folder/'nav.csv')
        key = (data['training']['signature'],data['source'],data['top'],data['cost_bps'],
               [(v['day'],v['baseline']) for v in nav])
        if common and common!=key:
            raise ValueError('数据、日期或交易口径不一致，请在同一数据集重新测试')
        common = key
        dates = [v['day'] for v in nav]
        curves[name] = [round(float(v['nav']),6) for v in nav]
        results.append(data)
    curves['同池等权'] = [round(float(v['baseline']),6) for v in nav]
    results.sort(key=lambda v:-v['fields']['total'])
    best = results[0]
    train = best['training']
    cost = best['cost_bps']/10000
    base = best['baseline']
    top = best['top']
    offsets = best['offsets']
    def metrics(name,s,delta='—',ic='—'):
        return row([dot(name),f"<b>{pct(s['total'])}</b>",delta,pct(s['drawdown']),ic,
                    str(s['trades']),f"{s['win']:.1%}" if s['win'] is not None else '—',pct(s['average'])])
    perf = table(['组合','净收益','超额 / 百分点','最大回撤','Rank IC','平仓笔数','交易胜率','单笔均值'],
                 [metrics(k['name'],k['fields'],f"{100*k['excess']:+.2f}",f"{k['ic']:.4f}") for k in results]
                 +[metrics('同池等权',base)])
    phase = table(['首次买入']+[v['start'][5:] for v in offsets]+['跑赢次数'],
                  [row([dot(k['name'])]+[pct(v['total']) for v in k['offsets']]+
                   [f"{sum(v['excess']>0 for v in k['offsets'])} / {len(k['offsets'])}"]) for k in results]+
                  [row([dot('同池等权')]+[pct(v['base']) for v in offsets]+['—'])])
    costs = table(['组合','不计成本','扣费后','差额 / 百分点','未能买入','顺延卖出'],
                  [row([dot(name),pct(before),pct(s['total']),f"{100*(s['total']-before):+.2f}",
                        str(s['skipped']),str(s['delayed'])])
                   for name,before,s in [(k['name'],k['no_cost'],k['fields']) for k in results]+
                       [('同池等权',best['base_no_cost'],base)]])
    factors = json.loads((HOME/'AlphaGen'/f'n{n}'/'factors.json').read_text(encoding='utf-8'))
    formulas = ''.join(f"<li>{escape(f['formula'])}<b>{f['weight']:+.4f}</b></li>" for f in factors['factors'])
    cards = ''
    for k in results:
        name = k['name']
        fields = k['fields']
        url,title,desc = MODELS[name]
        path = f'{name}/n{n}'
        links = [('逐笔交易','trades.csv'),('日评分','daily.csv'),('历史评分','scores.csv'),('审计信息','summary.json')]
        if (HOME/path/'daily_all.csv').exists():
            links.insert(2,('扩展评分','daily_all.csv'))
        files = ''.join(f'<a href="{path}/{file}">{label}</a>' for label,file in links)
        cards += f"""<article><h3>{dot(name)} <small>{title}</small></h3><p>{desc}</p>
          <p>未买入 {fields['skipped']} 笔 · 延期卖出 {fields['delayed']} 笔 · 期末持有 {fields['open']} 笔</p>
          <footer>{files}<a href="{url}">原项目 ↗</a></footer></article>"""
    legend = ''.join(f'<button data-id="{k}" aria-pressed="true">{dot(k)} <b></b></button>' for k in curves)
    all_negative = all(k['fields']['total']<0 for k in results)
    headline = ('四组均亏损，' if all_negative else '') + best['name'] + ' 净收益最高'
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>日 K 选股研究 · 沪深 A 股</title><style>{CSS}</style></head><body><main>
    <header><span>量化研究　/　沪深 A 股</span><span>{best['first']} 至 {best['end']}</span></header>
    <h1>{headline}</h1>
    <div class="lead">默认起点下，{best['name']} 收益为 <strong>{pct(best['fields']['total'])}</strong>，
    同池等权为 {pct(base['total'])}，相差 {best['excess']*100:+.2f} 个百分点。
    换用 {len(offsets)} 个调仓起点，{best['name']} 有 {sum(v['excess']>0 for v in offsets)} 次跑赢同池等权。</div>
    <section><div class="line"><h2>累计收益</h2><time id="date"></time></div><div id="legend">{legend}</div>
    <canvas role="img" aria-label="四种选股模型与同池等权的累计净收益曲线"></canvas>
    <p>点选图例隐藏曲线，移动鼠标或手指查看各日收益。每 5 个交易日等权买入排名前 {top}，每日收盘估值。</p>
    {perf}<p>超额为净收益之差。Rank IC 衡量每天的评分排序与未来五日收益排序的一致性，覆盖所有可计算标签。
    它为正时，排名靠前的股票仍可能下跌，且前 {top} 名的表现可能与整体排序不同。</p></section>
    <section><h2>调仓日改变后，结果有多稳定？</h2>{phase}
    <p>每列仅把首次买入推迟一个交易日，持有期与成本保持一致。每个起点都只做完整的五日交易。
    五条路径共享大部分行情，不能作为五次独立实验。上一节使用第一列，共 {best['fields']['rounds']} 轮。</p></section>
    <section><h2>扣除交易成本前后</h2>{costs}
    <p>固定首次买入时间和选股规则，仅将单边成本由 {cost:.2%} 调为零重跑。差额包含了费用对后续复利的影响。</p></section>
    <h2>模型与本地记录</h2><div class="cards">{cards}</div>
    <p>日评分反映文件内注明的行情日期。扩展评分将同一模型用于所有合格沪深股票，改变了截面分布，未纳入上表回测。</p>
    <section><h2>AlphaGen 选出的 {len(factors['factors'])} 条公式</h2><ul>{formulas}</ul>
    <p>系数作用于每个交易日内标准化后的因子排名。公式的字段和计算规则见
    <a href="AlphaGen/n{n}/factors.json">因子参数</a> 和工具说明。</p></section>
    <section><h2>实验记录</h2>
    <p><b>训练</b>　{train['first']} 至 {train['last']}，共 {train['days']} 个信号日、{train['samples']:,} 个有效样本，
    最后一个收益标签于 {train['last_exit']} 兑现。分界日 2025-12-30 留空，回测不重新拟合。</p>
    <p><b>回测</b>　{best['first']} 至 {best['last']} 共 {best['ic_days']} 个有效信号日。
    默认首笔买入 {best['fields']['entry']}，末轮计划卖出 {best['fields']['planned_exit']}，剩余现金不计利息。净值截至 {best['end']}。</p>
    <p><b>选样</b>　按过去 20 日平均成交额逐日选前 {n} 只，要求连续 35 个交易日都有有效行情且非 ST。
    名称取本地名单，仅作显示。申万三级按计入日期匹配，存在事后修订风险。</p>
    <p><b>成交</b>　T 日收盘打分，T+1 开盘买，T+6 开盘卖。停牌或开盘涨停不买，未成交份额留现金。
    停牌或开盘跌停顺延卖出，复牌后用参考前收衔接。双向各计 {cost:.2%}，连续入选同样计算卖出再买入的成本。</p>
    <p><b>边界</b>　同池等权也按相同交易规则执行。允许零股，不模拟订单簿、冲击成本或特殊限价制度。
    本次为单段历史实验，未验证跨市场周期的稳定性。模型分数没有收益率单位。</p>
    </section></main><script>const dates={json.dumps(dates)},series={json.dumps(curves,ensure_ascii=False)},colors={json.dumps(COLORS,ensure_ascii=False)};
    {JS}</script></body></html>"""
    target = HOME/('report.html' if n==200 else f'report-{n}.html')
    target.write_text(page,encoding='utf-8')
    print(target)

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#152e40;font:15px/1.75 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:36px 32px 64px}header,.line,footer,#legend{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px}
header,.line{justify-content:space-between}header{color:#437070;font-weight:600;border-bottom:1px solid #ccdadd;padding-bottom:14px}
h1{font-size:clamp(26px,4vw,40px);margin:30px 0 8px;line-height:1.42}h2{font-size:21px;margin:0 0 12px}h3{margin:0;font-size:19px}
section,article{padding:24px 28px;border-radius:16px;background:white;border:1px solid #e0e7e8}
section{margin:24px 0}p,small,time{color:#536978;font-size:14px}p{margin:12px 0 0}strong,a{color:#08766f}a{text-underline-offset:4px}
.lead{font-size:17px;max-width:910px;color:#354f61}i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}
button{background:white;border:1px solid #dae4e6;border-radius:8px;padding:6px 10px;cursor:pointer;color:inherit;font:inherit;font-size:14px}
button[aria-pressed=false]{opacity:.44;text-decoration:line-through}button b{display:inline-block;min-width:68px;text-align:right}
canvas{display:block;height:330px;width:100%;touch-action:pan-y}table{width:100%;white-space:nowrap;border-collapse:collapse}
th,td{text-align:right;padding:12px 10px;border-bottom:1px solid #e5ebed}th{font-size:13px;background:#f4f7f8;color:#516978}
th:first-child,td:first-child{text-align:left;font-weight:600}tbody tr:last-child{background:#fafcfc}
.scroll{overflow:auto;margin-top:16px}.cards,ul{display:grid;grid-template-columns:1fr 1fr;gap:14px}
ul{padding:0;gap:0 5%}li{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px dashed #dae1e2}
article{display:flex;flex-direction:column}footer{padding-top:14px;font-size:14px;margin-top:auto}
@media(max-width:780px){main{padding:18px 12px}section,article{padding:16px 12px}.cards,ul{grid-template-columns:1fr}
#legend{gap:6px}button{font-size:12px;padding:5px 7px}button b{min-width:54px}canvas{height:250px}
th,td{padding:10px 7px;font-size:13px}header{font-size:13px}}
"""
JS = """
const canvas=document.querySelector('canvas'), buttons=[...document.querySelectorAll('button')];
const last=dates.length-1, hidden=new Set(), left=52, right=16;
function draw(at=last){
 const w=canvas.clientWidth,h=canvas.clientHeight,ratio=window.devicePixelRatio||1;
 canvas.width=w*ratio;canvas.height=h*ratio;
 const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);
 const values=Object.values(series).flat(), step=.2;
 const bottom=Math.floor(Math.min(1,...values)/step)*step, top=Math.ceil(Math.max(1.01,...values)/step)*step;
 const x=i=>left+(w-left-right)*i/last, y=v=>18+(h-54)*(top-v)/(top-bottom);
 ctx.font='12px system-ui';ctx.fillStyle='#536978';ctx.textAlign='right';
 for(let t=bottom;t<=top+.001;t+=step){
   ctx.fillText(Math.round(100*(t-1))+'%',left-10,y(t)+4);
   ctx.strokeStyle=Math.abs(t-1)<.001?'#9baeb9':'#e8eef0';
   ctx.beginPath();ctx.moveTo(left,y(t));ctx.lineTo(w-right,y(t));ctx.stroke();
 }
 const ticks=w<560?3:7;
 for(let i=0;i<=ticks;i++){
   const k=Math.round(i*last/ticks);
   ctx.textAlign=i===ticks?'right':i===0?'left':'center';ctx.fillText(dates[k].slice(5),x(k),h-11);
 }
 document.querySelector('time').textContent=dates[at];
 ctx.strokeStyle='#9bb0b8';ctx.beginPath();ctx.moveTo(x(at),18);ctx.lineTo(x(at),h-36);ctx.stroke();
 for(const el of buttons){
   const key=el.dataset.id,v=series[key];
   el.querySelector('b').textContent=((v[at]-1)*100).toFixed(2)+'%';
   if(hidden.has(key))continue;
   ctx.strokeStyle=ctx.fillStyle=colors[key];ctx.lineWidth=2;
   ctx.setLineDash(key==='同池等权'?[5,4]:[]);ctx.beginPath();
   v.forEach((z,i)=>ctx.lineTo(x(i),y(z)));ctx.stroke();
   ctx.beginPath();ctx.arc(x(at),y(v[at]),3.5,0,2*Math.PI);ctx.fill();
 }
}
buttons.forEach(el=>el.onclick=()=>{const key=el.dataset.id;
 if(hidden.has(key))hidden.delete(key);else if(hidden.size<buttons.length-1)hidden.add(key);
 el.setAttribute('aria-pressed',String(!hidden.has(key)));draw()});
canvas.onpointermove=e=>draw(Math.max(0,Math.min(last,Math.round((e.offsetX-left)/(canvas.clientWidth-left-right)*last))));
canvas.onpointerleave=()=>draw();window.addEventListener('resize',()=>draw());draw();
"""

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--universe',type=int,default=200)
    report(parser.parse_args().universe)
