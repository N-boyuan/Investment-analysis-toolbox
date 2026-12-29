"""从投资分析根目录调用。默认使用北京时间当天，离线需指定有缓存的交易日。"""
import argparse
import json
from datetime import date, datetime, timedelta
from html import escape as esc
from pathlib import Path
from statistics import median
from src.data.base import A_SHARE
from src.data.storage import CN, atomic
from src.values import number
from .data import ROOT, fetch

HOME = Path(__file__).resolve().parents[1]
REV, PROFIT, CORE = 'TOTAL_OPERATE_INCOME','PARENT_NETPROFIT','DEDUCT_PARENT_NETPROFIT'
CFO, CAPEX = 'NETCASH_OPERATE','CONSTRUCT_LONG_ASSET'


def money(row, field):
    x = number(row.get(field))
    return x/1e8 if x is not None else None


def fmt(x, unit=''):
    return '—' if x is None else f'{x:,.2f}{unit}'


def growth(x, y):
    return None if x is None or y is None or y <= 0 else 100*(x/y-1)


def sub(a,b):
    return None if a is None or b is None else a-b


def prior(day):
    return str(int(day[:4])-1)+day[4:]


def single(rows, day, field):
    """只差分流量。缺相邻季度不能跨期相减，第一季本身即单季。"""
    x = money(rows.get(day,{}),field)
    if day.endswith('03-31'):
        return x
    end = date.fromisoformat(day)
    prev = end.replace(month=end.month-2,day=1)-timedelta(days=1)
    # 季末月份向前两个月，再取月初前一天。
    return sub(x,money(rows.get(str(prev),{}),field))


def table(labels, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{a}</th>' for a in labels.split())+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f'<td>{x}</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def valuation(m,h,inc,p,equity):
    day=date.fromisoformat(m['date'])
    snap=m['snapshot']
    price=snap.get('close')
    shares=number((equity or {}).get('shares'))
    if not shares or shares <= 0:
        return '<p>缺少行情日有效总股本，暂停市值和股价测算。请联网补采股本变动数据。</p>'
    pe=snap.get('pe_ttm')
    last=str(int(p[:4])-1)+'-12-31'
    # 滚动全年 = 今年累计 + 去年全年 − 去年同期。
    ytd=money(inc[p],PROFIT)
    tail=sub(money(inc.get(last,{}),PROFIT),money(inc.get(prior(p),{}),PROFIT))
    ttm=ytd if p.endswith('12-31') else (ytd+tail if None not in (ytd,tail) else None)
    if not price or not ttm or ttm<=0 or not pe or pe<=0:
        return '<p>盈利为负、报告期不一致或估值资料不足，停用市盈率模型。先审查收入、毛利能否覆盖费用和资金需求。</p>'
    cap=shares*price/1e8
    rows=[]
    for years in (1,3):
        start=day-timedelta(days=365*years)
        series=[float(r['peTTM']) for r in h if str(start)<r['date']<=str(day) and r['tradestatus']=='1' and (number(r['peTTM']) or 0)>0]
        if series:
            rows.append([f'近 {years} 年',len(series),fmt(median(series)),fmt(100*sum(x<=pe for x in series)/len(series),'%')])
    stats=table('统计窗口 正PE交易日（天） PE中位数（倍） 不高于当前PE的比例（%）',rows) if rows else '历史 PE 缺失'
    base=median(series) if len(series)>=400 else pe
    # 先固定利润，仅改变倍数，避免把估值回升和经营增长混为一谈。
    # 市值为亿元，总股本为股，全程保留原始精度，最后才格式化为元/股。
    scenarios = table('固定近四季利润 假设PE（倍） 情景市值（亿元） 情景股价（元/股） 当前市值所需利润（亿元）',
                      [[label,fmt(k),fmt(ttm*k),fmt(ttm*k*1e8/shares),fmt(cap/k)] for label,k in
                       [('当前倍数',pe),('历史中位数',base)] if label=='当前倍数' or len(series)>=400])
    return f"""<p>以 {day} 收盘价 {price:.2f} 元乘当日总股本 {shares:,.0f} 股（最近股本记录生效日 {equity['effective']}），估算市值 <b>{cap:,.2f} 亿元</b>。近四季归母利润 {ttm:.2f} 亿元。若给 {base:.2f} 倍 PE，支撑这一市值需盈利 {cap/base:.2f} 亿元，比近四季{('多' if cap/base>=ttm else '少')} {abs(cap/base-ttm):.2f} 亿元。</p>
    {stats}{scenarios}<p>情景股价 = 情景市值（亿元）÷ 行情日总股本（亿股）。表中固定近四季归母利润和总股本，只改变市盈率。行情源 PE 与财报计算口径可能有差异，当前倍数下的情景股价可能偏离收盘价。</p>
    <div class="model" data-cap="{cap}" data-earn="{ttm}" data-shares="{shares:.0f}">
    <h3>换个假设，结论还成立吗？</h3>
    <label>未来一年归母利润增速（%）<input type="number" value="0" min="-99" max="500" step="any"></label>
    <label>假设市盈率（倍）<input type="number" min="0.01" value="{pe}" step="any"></label>
    <output></output></div>
    <small>情景演算，非预测。初始利润按近四季不增长，倍数取当前 PE。历史参照为近三年正 PE 中位数（不足 400 日省略），每年按 365 天计算。假设未来总股本不变，含 H 股时统一按 A 股价折算，与两地实际合计市值有差异。</small>"""


def report(code, end, offline, peer):
    m,t,h,urls=fetch(code,end,offline,peer)
    inc=t['income']
    p=max(inc)
    prev=prior(p)
    cur,old=inc[p],inc.get(prev,{})
    snap=m['snapshot']
    name=esc(cur['SECURITY_NAME_ABBR'])
    def delta(field):
        return growth(money(cur,field),money(old,field))
    rev,profit=delta(REV),delta(PROFIT)
    cash=t['cash'].get(p,{})
    cf=money(cash,CFO)
    cfchange=growth(cf,money(t['cash'].get(prev,{}),CFO))
    core=money(cur,CORE)
    net=money(cur,PROFIT)
    single_yoy=growth(single(inc,p,PROFIT),single(inc,prev,PROFIT))
    note=json.loads((HOME/'references'/'filings.json').read_text('utf8')).get(code+'_'+p,{})
    if note and m['date']<note['published']:
        note={}
    title=note.get('title') or ('利润增速落后于收入' if None not in (rev,profit) and profit<rev else '先核对盈利与现金流')
    lead=note.get('lead','需要进一步核对产品结构、价格和回款条件，财务数字本身不能确认变化原因。')
    facts=f'营业总收入同比 {fmt(rev,"%")}，归母利润同比 {fmt(profit,"%")}，最近单季归母同比 {fmt(single_yoy,"%")}。经营现金流净额同比 {fmt(cfchange,"%")}。'
    items=sorted(t['products'],key=lambda r:r['REPORT_DATE'],reverse=True)
    products='没有可核验的分产品数据，请查看年报或半年报。'
    if items:
        dt=items[0]['REPORT_DATE']
        products=f'<small>产品结构截至 {dt[:10]}，最多列出六项。采用东方财富分部数据，内部交易抵销和产品归类可能与公司报告不同。</small>'
        products+=table('产品 收入（亿元） 收入占比（%） 毛利率（%）',[[esc(r['ITEM_NAME']),fmt(money(r,'MAIN_BUSINESS_INCOME')),fmt(100*r['MBI_RATIO'],'%'),fmt(None if r.get('GROSS_RPOFIT_RATIO') is None else 100*r['GROSS_RPOFIT_RATIO'],'%')] for r in items if r['REPORT_DATE']==dt][:6])
    compare=[]
    for rows in [inc,t['peer']]:
        if p not in rows: continue
        latest=rows[p]
        compare.append([esc(latest['SECURITY_NAME_ABBR'])]+[fmt(growth(money(latest,k),money(rows.get(prev,{}),k)),'%') for k in (REV,PROFIT,CORE)])
    comp=table('同期累计 收入同比（%） 归母同比（%） 扣非同比（%）',compare)
    if len(compare)<2: comp+='<small>未指定可比公司或同期缺报，不作同行排名。</small>'
    quarters=[]
    for d in sorted(inc)[-8:]:
        q=single(inc,d,PROFIT)
        # 每行仅覆盖三个月，避免把半年报或三季报的累计值当成单季。
        month=int(d[5:7])
        period=f'{d[:4]} 年 {month-2}–{month} 月'
        quarters.append([period,fmt(single(inc,d,REV)),fmt(q),fmt(growth(q,single(inc,prior(d),PROFIT)),'%'),fmt(single(inc,d,CORE)),fmt(single(t['cash'],d,CFO))])
    quality=[]
    for label,key,field in [('归母净利润','income',PROFIT),('扣非归母','income',CORE),('经营净现金流','cash',CFO),('购建长期资产支出','cash',CAPEX),('期末应收账款','balance','ACCOUNTS_RECE'),('期末存货','balance','INVENTORY'),('期末短期借款','balance','SHORT_LOAN')]:
        a,b=[money(t[key].get(day,{}),field) for day in (p,prev)]
        quality.append([label+'（亿元）',fmt(a),fmt(b),fmt(growth(a,b),'%')])
    for label,field in [('毛利率','XSMLL'),('加权 ROE','ROEJQ'),('资产负债率','ZCFZL')]:
        a,b=[number(t['ratios'].get(day,{}).get(field)) for day in (p,prev)]
        quality.append([label+'（%）',fmt(a,'%'),fmt(b,'%'),fmt(sub(a,b),' 个百分点')])
    labels=dict(income='利润表',balance='资产负债表',cash='现金流量表',ratios='主要指标',products='业务构成',peer='同行报表',equity='股本变动')
    links=''.join(f'<a href="{esc(url)}">{labels[key]}</a> ' for key,url in urls.items())
    if note: links+=f'<a href="{esc(note["url"])}">公司三季报原文</a>'
    cards=''.join(f'<div>{label}<strong>{val}</strong></div>' for label,val in [('营业总收入（亿元）',fmt(money(cur,REV))),('归母净利润（亿元）',fmt(net)),('扣非归母（亿元）',fmt(core)),('市盈率 TTM',fmt(snap.get('pe_ttm'),' 倍'))])
    check=note.get('check','下期对照扣非增速、应收和存货增速，再查看经营现金流是否跟上利润。')
    model=valuation(m,h,inc,p,t['equity']) if not (snap.get('industry') or '').startswith('J') else '金融企业需另核资产质量和资本充足率，停用通用估值。'
    return name,m['date'],f"""<section id="{code}"><header><small>{code}　/　{esc(snap.get('industry') or '')}　/　行情 {m['date']}</small>
    <h1>{name}</h1><h2>{esc(title)}</h2><p>{facts}</p><p>{esc(lead)}</p>
    <small>累计至 {p}　·　公告 {cur['NOTICE_DATE'][:10]}　·　金额以人民币计，各表标明单位</small><div class="cards">{cards}</div></header>
    <article><h2>01　公司靠什么赚钱</h2>{products}<h3>同一报告期，与同行对照</h3>{comp}<small>各公司产品与客户结构不同，单一同行仅作参照。</small></article>
    <article><h2>02　拆开季度，增长能否延续</h2><p>每行仅统计该季度的三个月。第二至第四季度用当年累计数减去上一期累计数，先按元计算，再换算成亿元。同比与上年同一季度比较。</p>{table('单季区间 总收入（亿元） 归母（亿元） 归母同比（%） 扣非归母（亿元） 经营净现金流（亿元）',quarters)}</article>
    <article><h2>03　利润来自哪里，现金去了哪里</h2><p>归母与扣非相差 {fmt(sub(net,core))} 亿元。经营净现金流扣除购建长期资产支出后余 {fmt(sub(cf,money(cash,CAPEX)))} 亿元。该差额未覆盖全部投资及筹资活动。下表利润、现金流和加权 ROE 等为年初至报告期末累计口径，应收、存货、借款和资产负债率为期末值。</p>{table('指标（单位） 本期 上年同期 同比变化',quality)}<p class="check"><b>下次披露重点</b>　{esc(check)}</p></article>
    <article><h2>04　现在的市值需要多少利润</h2>{model}</article>
    <details><summary>来源与计算口径</summary><p>{links}</p>收盘价与历史市盈率来自 BaoStock。总股本、财报和分部来自东方财富。单季数按年内累计差分，第一季直接取值。比率比较使用百分点。上期非正不算增速，缺数据记为 —。按公告日截断，历史数据仍可能被重述。仅供研究。</details></section>"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock',nargs='+',required=True)
    parser.add_argument('--peer',nargs='+',help='按顺序为每家公司指定一只同行')
    parser.add_argument('--date',type=date.fromisoformat,default=datetime.now(CN).date())
    parser.add_argument('--offline',action='store_true')
    a=parser.parse_args()
    if (a.peer and len(a.peer)!=len(a.stock)) or not all(A_SHARE.fullmatch(c) for c in a.stock+(a.peer or [])):
        parser.error('请用 sh.600519 等格式，同行数量应与股票数相同')
    pages=[report(c,a.date,a.offline,peer) for c,peer in zip(a.stock,a.peer or [None]*len(a.stock))]
    nav=''.join(f'<a href="#{c}">{v[0]}</a>' for c,v in zip(a.stock,pages))
    layout=(HOME/'assets'/'report.html').read_text('utf8')
    html=layout.replace('@@NAV@@',nav).replace('@@BODY@@',''.join(v[2] for v in pages))
    path=ROOT/'reports'/pages[0][1]/('_'.join(a.stock)+'.html')
    atomic(path,html.encode())
    print(path)


if __name__=='__main__':
    main()
