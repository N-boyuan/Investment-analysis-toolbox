"""模型报告和训练产物的本地写入。"""
import json
import numpy as np
from engine.dataset import atomic

def save_json(path,value):
    atomic(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=str).encode())


def csv(path, frame):
    atomic(path, frame.to_csv(index=False, float_format='%.9g').encode('utf-8-sig'))


STYLE = """<style>
body{margin:32px auto;max-width:1040px;padding:0 14px;font:16px/1.65 system-ui;color:#17314c}
h1,h2{line-height:1.3}h2{margin-top:36px;font-size:20px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;padding:9px 4px;border-bottom:1px solid #dce5ed}
th{background:#e8f2f5;position:sticky;top:0}td:first-child,th:first-child{text-align:left}
p{color:#496179}a{color:#057469}aside{background:#ecf7f3;border-left:4px solid #087667;padding:15px}
@media(max-width:680px){thead{display:none}tr{display:grid;grid-template-columns:1fr 1fr;margin:14px 0}
td{display:flex;justify-content:space-between;gap:2px;padding:6px;font-size:13px}
td:before{content:attr(data-name);color:#53677b}td:first-child{grid-column:1/-1;background:#e8f2f5;font-weight:bold}}
</style>"""


def write_page(path, title, content):
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{title}</title>{STYLE}<body><h1>{title}</h1>{content}
    <script>for(const t of document.tables) for(const r of t.tBodies[0].rows)
    for(const c of r.cells)c.dataset.name=t.rows[0].cells[c.cellIndex].textContent;</script></body></html>"""
    atomic(path, html.encode())


def outcome_table(stats, field, sample):
    """把历史候选与模拟成交分开展示。样本过少时标记，缺失统计量显示横线。"""
    import pandas as pd
    t = stats[(stats.field==field)&(stats.sample==sample)].copy()
    cols = ['band','n','risk_mean','loss_rate','large_loss_rate','loss_mean','loss_median','mean_return']
    t = t[cols]
    for col in cols[2:]:
        t[col] = t[col].map(lambda v:f'{v:.2%}' if pd.notna(v) else '—')
    t['n'] = t.n.map(lambda n:f'{n:,}' + (' *' if n<100 else ''))
    t.columns = [field+' 区间','有效数','平均 risk','亏损率','亏损 ≥5%','亏时均值','亏时中位数','全部均值']
    return t.to_html(index=False,border=0)


def outcome_section(stats):
    """滚动五日模型的读数说明，与评分页共用回测口径。"""
    sub = stats[(stats.regime=='rolling') & (stats.h==5)]
    return f"""<h2 id="outcomes">怎样读 risk 和 score</h2>
    <p><b>risk</b> 是候选股从 T+1 开盘到 T+6 开盘亏损至少 5% 的模型估计。0.12 表示模型估计 12%，
    不等于任意亏损的概率，也不代表会跌 12%。<b>score</b> 是候选内收益分位预测减 0.5 × risk，用于从高到低重排。
    0.50 不表示收益率或胜率。按区间左含右不含查表，分数与风险分别分组。</p>
    <h3>全部候选 · 五日滚动预测</h3>
    <p>每个信号日先取 200 只，即使暂停开仓也计入。仅统计有完整报价的五日毛收益。
    亏损率为收益小于零的比例，亏时均值和中位数仅统计亏损记录。每只股票每天算一条，持有窗口会重叠。</p>
    {outcome_table(sub,'risk','candidates')}
    <details><summary>按综合评分 score 查看</summary>{outcome_table(sub,'score','candidates')}</details>
    <h3>动态方案 · 已平仓的模拟交易</h3>
    <p>用信号日期和股票代码匹配历史预测，计入市场过滤、成交约束、顺延卖出和 0.10% 往返成本。
    表中收益为逐笔净收益。这里的亏损 ≥5% 与上表毛收益标签口径不同。* 表示少于 100 条，横线表示无可用样本。</p>
    {outcome_table(sub,'risk','closed')}
    <details><summary>按综合评分 score 查看</summary>{outcome_table(sub,'score','closed')}</details>
    <p>这些比例只描述该段历史。模型未经概率校准，同一风险档内股票的实际表现仍有差异。
    <a href="outcomes.csv">下载全部持有期与两种训练方式的分组结果</a></p>"""


def chart(lines):
    """净值曲线共用一个纵轴，固定从 1 起算。"""
    a = np.array([data for _,_,data in lines])
    lo,hi = np.floor(a.min()*10)/10,np.ceil(a.max()*10)/10
    y = lambda v: 220-195*(v-lo)/max(hi-lo,.1)
    svg = ['<svg viewBox="0 0 880 248" role="img" aria-label="五日模型累计净值" style="width:100%">']
    for v in np.linspace(lo,hi,5):
        svg.append(f'<path d="M55 {y(v)}H865" stroke="#aac1cc" opacity=".45"/><text x="8" y="{y(v)+5}" fill="#53677b">{v:.2f}</text>')
    for name,color,data in lines:
        path = ' '.join(f'{55+810*i/(len(data)-1):.1f},{y(v):.1f}' for i,v in enumerate(data))
        svg.append(f'<polyline points="{path}" stroke="{color}" fill="none" stroke-width="2.4"/>')
    svg.append('</svg>')
    return '　'.join(f'<b style="color:{color}">━ {name}</b>' for name,color,_ in lines)+''.join(svg)
