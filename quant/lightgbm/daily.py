"""收盘后运行 python daily.py 更新行情、存档 TOP10 并复核。--offline 用缓存，--verify-only 不新增名单。"""
import argparse
from datetime import datetime,timedelta
from html import escape

import duckdb
import pandas as pd

from engine.dataset import DB, refresh
from engine.reporting import csv,write_page
from engine.sector_data import source_info
from engine.top10 import CN,ROOT,archive,read_records,history,evaluate,save_once
from engine.ranking import folder
from engine.paths import score


def latest(offline, verify_only):
    now = datetime.now(CN)
    end = now.date() if now.hour>=15 else now.date()-timedelta(days=1)
    while end.weekday()>=5:
        end -= timedelta(days=1)
    if not offline:
        try:
            return refresh(end,21),''
        except Exception as exc:
            # 交易日历或行情接口暂时不可用时，显式标明数据日期，不用今天的日期写旧名单。
            print('刷新失败，尝试本地完整快照',exc)
    with duckdb.connect(str(DB),read_only=True) as db:
        day = db.execute("select max(day) from snapshots where kind='bars' and day<=?",[end]).fetchone()[0]
        if day is None:
            raise ValueError('没有完整行情快照')
        if not verify_only and not (ROOT/'records'/f'{day}.csv').exists():
            if not db.execute("select 1 from snapshots where day=? and kind='universe'",[day]).fetchone():
                raise ValueError('最近交易日缺少股票名单，请补齐后再评分，或用 --verify-only 只复核')
    return day, ('离线读取' if offline else '刷新失败，使用缓存') + f'，行情截至 {day}。'


def capture(day):
    """优先取当天原始日报，避免覆盖已有评分。首次评分后保留当时的版本及原始估计。"""
    dest = ROOT/'records'/f'{day}.csv'
    if dest.exists():
        return dest
    info = source_info()
    root = folder(info,'report')
    previous = root/'daily'/str(day)/'watchlist.csv'
    ranking = root/'win'/'rankings'/str(day)/'scores.csv'
    if previous.exists():
        r = pd.read_csv(previous)
        return archive(str(day),r,root.name,info['asof'],signals=dict(zip(r.code,r.signal)))
    r = pd.read_csv(ranking) if ranking.exists() else score(info,day)
    return archive(str(day),r,root.name,info['asof'])


def capture_risk(day, root=ROOT):
    """原名单和新前十共享同一份当日估计。保留两套名次，不修改此前的预测。"""
    dest = root/'v74'/f'{day}.csv'
    if dest.is_file():
        return dest
    info = source_info()
    if str(day)<info['asof'] or not (folder(info)/'risk'/'model.json').exists():
        return None
    from engine.risk import score as risk_score
    previous = pd.read_csv(root/'records'/f'{day}.csv')
    rows = risk_score(info,day)
    rows['rank74'] = rows.rank74.astype(int)
    rows['original_rank'] = rows.code.map(previous.set_index('code')['rank']).astype('Int64')
    rows = rows[(rows.rank74<=10)|rows.original_rank.notna()].copy()
    if rows.original_rank.count()!=10 or not rows.code.is_unique:
        raise ValueError('风险评分与原始候选代码未对齐，请核对行情和初筛版本')
    rows.insert(0,'day',str(day))
    rows['trained_through'] = info['asof']
    rows['model'] = folder(info).name
    rows['recorded_at'] = datetime.now(CN).isoformat(timespec='seconds')
    save_once(dest,rows)
    return dest


def risk_view(root,asof,today):
    dest = root/'v74'/f'{asof}.csv'
    if not dest.exists():
        return '<p>此日期没有已保存的 V7.4 预测。</p>'
    f = pd.read_csv(dest)
    original = f.dropna(subset=['original_rank']).sort_values('original_rank')
    ranked = f.sort_values('rank74').head(10)
    if (not f.code.is_unique or f.model.nunique()!=1
            or original.code.tolist()!=today.sort_values('rank').code.tolist()
            or ranked.rank74.tolist()!=list(range(1,11)) or not f.day.eq(asof).all()
            or not f.trained_through.le(asof).all()):
        raise ValueError('风险存档与名单或交易日不一致')
    # 只链接该批次所属的回测，旧档不跟随新模型切换。
    audit = f"../v7/{f.model.iloc[0]}/risk/index.html"
    reference = f'<a href="{audit}">对照年度回测及预测偏差</a>' if (root/audit).is_file() else ''
    def estimates(rows):
        return table([{'原排名':str(int(r.original_rank)) if pd.notna(r.original_rank) else '—',
                       '新排名':str(r.rank74),'股票':f'{r.name} {r.code[3:]}',
                       '盈利概率':f'{r.win:.2%}','预期净收益':f'{r.net:+.3%}',
                       '盈利时预计赚':pct(r.gain),'亏损时预计亏':pct(r.loss),
                       '浮亏≥5%概率':f'{r.underwater:.2%}','预期盈亏比':f'{r.payoff:.2f}'}
                      for r in rows.itertuples()])
    return f"""<h3>原前十 · 按 V7.4 估计风险</h3>
    <p>两张风险表都假设下一开盘能买入，按 V7.3 每日动态退出。上方原评分采用 V7.1 固定退出条件。
    不同退出规则的概率不可直接比较。模型可能高估盈利概率、低估浮亏风险。名单只作观察。{reference}</p>
    {estimates(original)}
    <h3>V7.4 实验排名 · 同一候选池重新排序</h3>
    {estimates(ranked)}
    <p>新旧前十重合 {ranked.original_rank.count()} 只。原排名为横线表示未进原前十。浮亏看卖出前日内低点及卖出开盘相对买价的跌幅。
    预期净收益将赚时和亏时的平均净收益按概率加权。预期盈亏比是两者绝对值之比。
    <a href="v74/{asof}.csv">下载两组风险估计</a></p>"""


def pct(x):
    return '—' if pd.isna(x) else f'{x:+.2%}'


def pp(x):
    return '—' if pd.isna(x) else f'{x:+.2f}'


def table(rows):
    return pd.DataFrame(rows).to_html(index=False,border=0,na_rep='—') if rows else ''


def report(asof,notice='',root=ROOT):
    raw = read_records(asof,root)
    days,bars = history(raw,asof)
    detail,summary = evaluate(raw,days,bars)
    csv(root/'validation.csv',detail)
    csv(root/'summary.csv',summary)
    today = detail[detail.day.eq(asof) & detail.kind.eq('records')]
    live = summary[summary.kind=='records']
    mature = live[live.complete]
    last = days[-4:-1][::-1]
    names = {'records':'实际存档','replay':'历史回放'}

    def row(r):
        return {'入选日':r.day, '来源':names[r.kind], '今日上涨':f'{r.up}/{r.quoted}' if r.quoted else '—',
                '今日均涨跌':pct(r.today),'入选以来':pct(r.cumulative),
                '次日开盘至今':pct(r.open_to_close),'今天仍在前十':int(r.repeat) if pd.notna(r.repeat) else '—',
                '模拟已退出':int(r.closed)}

    recent = []
    for day in last:
        batch = summary[summary.day==day]
        if batch.empty:
            recent.append({'入选日':day,'来源':'无存档'})
        else:
            recent.extend(row(r) for r in batch.itertuples())

    def group(r):
        f = detail[detail.day.eq(r.day) & detail.kind.eq(r.kind)]
        data = [{'股票':f'{v.name} {v.code[3:]}','原排名':v.rank,
                 '今日排名':int(v.latest_rank) if pd.notna(v.latest_rank) else '—',
                 '今日涨跌':pct(v.today),'入选以来':pct(v.cumulative),'较买价最低':pct(v.low),
                 '最大回撤':pct(v.dd),'模拟状态':v.status,'退出净收益':pct(v.net)} for v in f.itertuples()]
        return f"""<details><summary>{r.day}　{names[r.kind]}　·　第 {r.age} 个交易日　·　入选以来 {pct(r.cumulative)}</summary>
        {table(data)}<p><a href="{r.kind}/{r.day}.csv">原始名单和预测</a>　模拟未买入 {r.blocked} 只，已退出 {r.closed} 只。</p></details>"""

    def progress(r):
        return {'入选日':r.day, '第1日':pct(r.d1), '第2日':pct(r.d2), '第3日':pct(r.d3),
                '退出数':int(r.closed),'预计盈利率':f'{r.expected_win:.2%}' if r.complete else '待结算',
                '实际盈利率':f'{r.actual_win:.2%}' if r.complete else '—',
                '胜率差（百分点）':pp(r.win_error_pp),'收益差（百分点）':pp(r.net_error_pp)}

    current = '当日没有已存档的名单。'
    if len(today):
        current = table([{'排名':r.rank,'标的':r.name+' '+r.code[3:],'行业':r.sector,
                          '收盘（元）':f'{r.close:.2f}','盈利估计':f'{r.win_estimate:.2%}',
                          '净收益估计':f'{r.clipped_net_estimate:+.3%}','原始标记':r.signal}
                         for r in today.itertuples()])
        current += f'<p><a href="records/{asof}.csv">下载当期 TOP10</a>　从下一交易日开始验证。</p>'
        current += risk_view(root,asof,today)
    parts = []
    for kind in ('records','replay'):
        g = summary[(summary.kind==kind)&(summary.age>0)]
        if g.empty:
            continue
        parts.append(f'<h3>{names[kind]}</h3>'+table([progress(r) for r in g.itertuples()]))
        parts.extend(group(r) for r in g.itertuples())
    replay = summary[summary.kind=='replay']
    note = ''
    if len(replay):
        cutoff = raw.loc[raw.kind=='replay','trained_through'].max()
        note = f'历史回放是事后重建，训练数据截至 {cutoff}，只用于演示，不计入实际存档。'
    parallel = ('<p><a href="../strategies/index.html">查看稳健分批、动态分散和集中进取的独立模拟账户</a></p>'
                if (root.parent/'strategies'/'index.html').is_file() else '')
    write_page(root/'index.html','TOP10 每日验证',f"""
    <style>body{{max-width:1120px}}h1{{font-size:28px}}h3{{font-size:16px}}
    summary{{color:#006a63;cursor:pointer;font-weight:600}}details{{padding:14px 0;border-bottom:1px solid #dce5ed}}
    td,th{{font-size:14px}}tbody tr:hover{{background:#f3f9fb}}aside b{{font-size:19px}}
    @media(max-width:860px){{thead{{display:none}}tr{{display:grid;grid-template-columns:1fr 1fr}}
    td{{display:flex;justify-content:space-between;font-size:13px;gap:4px}}td:before{{content:attr(data-name);color:#53677b}}
    td:first-child{{grid-column:1/-1;background:#e8f2f5}}}}@media(max-width:450px){{tr{{display:block}}}}</style>
    <p>行情截至 {asof}　·　V7.1 候选排名与 V7.4 风险估计　·　{escape(notice)}</p>
    {parallel}<aside><b>实际存档 {len(live)} 期　完整结算 {len(mature)} 期</b><br>
    未结束的批次只看进展。全部名单按观察组合复核，暂停开仓的日期没有实际买入指令。{note}</aside>
    <h2>01　前三个交易日选出的股票，今天表现如何</h2>
    {table(recent)}
    <p>每期等权计算。今日涨跌对比当日参考前收，入选以来从信号日收盘起算，次日开盘至今仅统计可模拟买入者。
    这三项均追踪至今日收盘，不扣费，即使已模拟卖出仍继续观察。停牌、缺失和未到期不按零涨幅处理。</p>
    <h2>02　当日名单</h2>{current}
    <h2>03　逐期核对原名单与 V7.1 退出结果</h2>
    <p>第 1、2、3 日为从入选收盘到对应交易日收盘的累计表现。盈利估计针对完整退出路径，
    不能用一天涨跌判定。每批所有可买入股票退出后，才计算实际减预测的差值。展开日期可查看每只股票。</p>
    {''.join(parts) or '<p>等待下一交易日。</p>'}
    <details><summary>验证口径与风险指标</summary>
    <p>复用 V7.1 路径标签。假设下一交易日开盘买入，受阻则取消。收盘浮盈达到 1%、浮亏达到 5% 或持有满 20 个交易日时触发卖出，
    下一开盘执行，受阻顺延。往返成本 0.10%。只验证模型评分，不模拟账户资金分配。未买入的不参与预测偏差。</p>
    <p>实际盈利率按完整退出后的净收益大于零统计，预计盈利率为同一批可买入股票的平均盈利估计。
    收益差按训练口径将逐笔净收益限制在 ±20% 后减预测，再取均值。退出净收益保留原始值。
    较买价最低使用卖出前的日内最低价及实际卖出开盘价。最大回撤取买入开盘、持仓日收盘及卖出开盘序列相对历史峰值的最深跌幅，可能低估盘中回撤。</p></details>
    <p><a href="summary.csv">逐期汇总 CSV</a>　<a href="validation.csv">逐股结果 CSV</a></p>""")
    print('验证日期',asof,'实际存档',len(live),'完整结算',len(mature),'历史回放',len(replay))
    print(root/'index.html')
    return detail,summary


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true',help='仅使用本地已提交的行情快照')
    parser.add_argument('--verify-only',action='store_true',help='只更新验证结果，不生成当日排名')
    args = parser.parse_args()
    day,notice = latest(args.offline,args.verify_only)
    if not args.verify_only:
        print('TOP10',capture(day))
        path = capture_risk(day)
        if path:
            print('V7.4 风险估计',path)
    from profiles import HOME, ACTIVE, load
    if HOME.exists():
        from engine.forward import run
        run(day,{key:load(key) for key in ACTIVE},verify_only=args.verify_only)
    report(str(day),notice)
