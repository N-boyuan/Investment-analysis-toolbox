"""用 V7.2 相同的买入计划对照独立持仓模型。只有收盘时已知的预测可进入退出规则。"""
import argparse
import numpy as np
import pandas as pd

from engine.reporting import csv, write_page, chart
from engine.paths import verify
from engine.sector_data import source_info
from engine.ranking import folder
from engine.regime import prepare, replay_cases
from research.regime import paired_range
from engine.holding import predictions, sale_grid, targets, decision, lookup, RISK_LIMIT, SPLIT, WHOLE, train

EXPERIMENTS = {
    'confirm': ('V7.2 顺势留三分之一', SPLIT),
    'veto': ('模型复核续持', SPLIT),
    'loss': ('模型提前止损', SPLIT),
    'tail': ('模型管理剩余三分之一', SPLIT),
    'profit': ('模型管理整笔止盈', WHOLE),
    'daily': ('模型逐日判断整笔退出', WHOLE),
    # 同样移除固定止盈的对照，区分预测贡献和延长持有时间的影响。
    'time': ('仅止损与到期', WHOLE),
    'risk': ('只用三日风险预测', WHOLE),
    'extra': ('只用续持收益预测', WHOLE),
}


def diagnose(m, forecast, detail, root):
    """在基准实际买入日收盘检验两个模型；标签只供复核，不传入账户撮合。"""
    tr = pd.read_csv(detail/'confirm'/'trades.csv').dropna(subset=['buy']).copy()
    t = tr.buy.map({day:i for i,day in enumerate(m.days)}).to_numpy()
    j = tr.code.map(m.mapping).to_numpy()
    point = np.array([forecast(i,i-1,c) for i,c in zip(t,tr.code)])
    valid = np.asarray(m.active,dtype=bool) & (m.p>0) & (m.c>0)
    prices = np.divide(m.c,m.p,where=valid,out=np.ones_like(m.c))
    opening = prices.cumprod(axis=0)/prices*np.divide(m.o,m.p,where=m.p>0,out=np.ones_like(m.o))
    keep, end, extra, risk = targets(opening,sale_grid(m),t,j)
    frame = tr[['buy','code']].copy()
    frame['extra_pred'], frame['risk_pred'] = point.T
    frame['extra_actual'], frame['risk_actual'] = np.nan, np.nan
    frame.loc[keep,'extra_actual'] = extra
    frame.loc[keep,'risk_actual'] = risk
    csv(root/'diagnostics.csv',frame)
    return frame.dropna()


def compare(info):
    p, meta = predictions(info)
    with np.load(verify(info)/'rolling.npz') as path:
        np.testing.assert_array_equal(p['codes'],path['codes'])
    prepared = prepare(info)
    m = prepared[0]
    forecast = lookup(p, m)
    def policy(key, market, states, flags):
        return decision(key, market, states, flags, forecast)
    result, _, curves, _ = replay_cases(info, prepared, EXPERIMENTS, 'hold', policy)
    root = folder(info,'report')/'hold'
    detail = folder(info,'detail')/'hold'
    ref = root.parent/'regime'/'summary.csv'
    if ref.is_file():
        cols = ['closed','mean','total','dd','win','payoff']
        old = pd.read_csv(ref).query("key=='confirm'").set_index('period')
        new = result[result.key=='confirm'].set_index('period')
        np.testing.assert_allclose(new[cols],old.loc[new.index,cols],atol=1e-8)
    frame = diagnose(m, forecast, detail, root)
    print(frame.groupby(frame.extra_pred>0).extra_actual.agg(['mean','size']))
    print(frame.groupby(frame.risk_pred>=RISK_LIMIT).risk_actual.agg(['mean','size']))
    report(root, detail, result, curves, frame, meta)


def report(root, detail, result, curves, frame, meta):
    full, early, late, stress = (result[result.period==p].set_index('key')
                                  for p in ('full','early','late','stress'))
    base, daily, time = (full.loc[k] for k in ('confirm','daily','time'))
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False, border=0, escape=False)
    def label(k):
        return EXPERIMENTS[k][0]
    def link(k, file, caption):
        path = (detail/k/file).relative_to(root, walk_up=True).as_posix()
        return f'<a href="{path}">{caption}</a>'
    def score(k):
        r = full.loc[k]
        return {'退出方案':label(k), '逐笔胜率':f'{r.win:.2%}', '盈亏比':f'{r.payoff:.2f}',
                '账户收益':f'{r.total:+.2%}', '年化夏普':f'{r.sharpe:.2f}', '最大回撤':f'{r.dd:.2%}',
                '后段胜率':f'{late.loc[k,"win"]:.2%}', '高成本收益':f'{stress.loc[k,"total"]:+.2%}'}
    def risk(k):
        r = full.loc[k]
        tr = pd.read_csv(detail/k/'trades.csv').query("status=='closed'")
        nav = pd.read_csv(detail/k/'nav.csv')
        cal = dict(zip(nav.day,nav.index))
        held = tr.sell.map(cal)-tr.buy.map(cal)
        legs = link(k,'legs.csv','分批') if EXPERIMENTS[k][1]==SPLIT else ''
        return {'退出方案':label(k),'平均赚':f'{r.mean_gain:+.2%}', '平均亏':f'{r.mean_loss:.2%}',
                '最差单笔':f'{r.worst:.2%}', '平均仓位':f'{r.exposure:.2%}', '持有天数':f'{held.mean():.1f}',
                '平仓明细':link(k,'trades.csv',f'{r.closed:,}'), '复核':link(k,'nav.csv','净值')+' '+legs}
    def segment(name, data):
        b, r = data.loc['confirm'], data.loc['daily']
        return {'窗口':name, '信号日期':f"{r['first']} 至 {r['last']}", '盈利 / 平仓':f'{r.wins:,} / {r.closed:,}',
                '逐笔胜率':f'{r.win:.2%}', '账户收益':f'{r.total:+.2%}', '夏普':f'{r.sharpe:.2f}',
                'V7.2 收益':f'{b.total:+.2%}', 'V7.2 夏普':f'{b.sharpe:.2f}'}
    def bucket(name, block):
        if not len(block):
            return {'预测分组':name, '笔数':0, '实际多持一天均值':'—', '实际三日风险发生率':'—'}
        return {'预测分组':name, '笔数':len(block), '实际多持一天均值':f'{block.extra_actual.mean():+.3%}',
                '实际三日风险发生率':f'{block.risk_actual.mean():.2%}'}
    def interval(k):
        lo, hi = paired_range(curves['daily'],curves[k])
        return f'{lo:+.2f} 至 {hi:+.2f} 个百分点'
    risk_high = frame.risk_pred>=RISK_LIMIT
    positive = frame.extra_pred>0
    worst = pd.read_csv(detail/'daily'/'trades.csv').nsmallest(1,'net').iloc[0]
    lines = [('V7.2','#61708b',curves['confirm']), ('模型逐日退出','#007562',curves['daily']),
             ('仅止损与到期','#b46224',curves['time'])]
    write_page(root/'index.html','V7.3 · 持仓模型能否改进卖点', f"""
    <style>body{{max-width:1140px}}h1{{font-size:28px}}details{{margin:18px 0}}
    summary{{color:#066d64;font-weight:bold;cursor:pointer}}
    @media(max-width:760px){{tr{{display:block}}td{{display:flex}}h1{{font-size:22px}}}}</style>
    <p>{daily['first']} 至 {daily['last']} 发出信号 · 估值至 {daily['asof']} · 沪深合格池 · 研究回测</p>
    <aside>模型逐日决定整笔退出时，年化夏普从 <b>{base.sharpe:.2f}</b> 变为 <b>{daily.sharpe:.2f}</b>，
    账户收益从 {base.total:+.2%} 变为 {daily.total:+.2%}，胜率从 {base.win:.2%} 变为 {daily.win:.2%}。
    后段胜率 {late.loc['daily','win']:.2%}，请结合平均盈利、平均亏损与单笔风险判断。</aside>
    <h2>01　同样的开仓计划，分别改变卖点</h2>
    {table([score(k) for k in EXPERIMENTS])}
    <p>前六行比较介入程度。最后三行去掉固定止盈，分别检验延长持有、单用风险模型和单用收益模型。
    所有方案按相同排名、市场减仓规则及一字跌停过滤生成买单。持仓占款会改变实际成交数量与金额。</p>
    {chart(lines)}
    <p>横轴从 {daily['first']} 至 {daily['asof']}。纵轴为扣费账户净值，初始资金 500 万，分五批轮换。
    年化夏普取每日账户简单收益均值除以样本标准差再乘以 √250，无风险利率取零，包含空仓日。</p>
    <h2>02　收益有多少来自延长持有</h2>
    <p>只保留 5% 止损和 20 日到期，账户收益已达 {time.total:+.2%}，夏普 {time.sharpe:.2f}。
    在此基础上，模型逐日退出的收益差为 {(daily.total-time.total)*100:+.2f} 个百分点。
    两条净值曲线按连续 20 个交易日配对重采样 2,000 次，收益差的 95% 区间为 {interval('time')}。
    相对 V7.2 的对应区间为 {interval('confirm')}。区间跨零时，无法确定谁有稳定优势。</p>
    {table([segment(name,df) for name,df in [('前段',early),('后段',late),('全期',full),('高成本',stress)]])}
    <p>前后段独立空仓启动，前段预留退出期，后段取最后 80 个信号日。高成本将往返费率从 0.10% 提高到 0.30%。
    历史已经用于选型，后段也只作为稳定性检查。重采样没有消除反复比较规则的偏差。</p>
    <h2>03　两项预测各自有多大用处</h2>
    <p>在 V7.2 实际买入当天收盘取一次预测，保留有完整结果的 {len(frame):,} 笔。前两行按三日风险划分，后两行按续持收益划分，不能跨组相加。</p>
    {table([bucket('三日风险估计 ≥ 15%',frame[risk_high]),bucket('三日风险估计 < 15%',frame[~risk_high]),
            bucket('预计多持一天收益为正',frame[positive]),bucket('预计多持一天收益非正',frame[~positive])])}
    <p>以今天收盘为 T。多持一天收益比较 T+2 与 T+1 发单卖出能得到的开盘价，已衔接除权。
    三日风险指选择 T+2、T+3、T+4 任一开盘卖出，相对 T+1 卖出少收至少 5%。
    开盘受阻按实际可模拟卖出日顺延。这里不含盘中最低价，风险概率未经校准。
    <a href="diagnostics.csv">下载逐笔预测和实现值</a></p>
    <h2>04　资金占用与尾部亏损</h2>
    {table([risk(k) for k in EXPERIMENTS])}
    <p>持有天数按买入至最后卖出的交易日间隔计算，包含卖出受阻。逐日退出组最差一笔为 {worst.code}，
    {worst.buy} 以 {worst.buy_price:.2f} 元买入，{worst.sell} 以 {worst.sell_price:.2f} 元卖出，
    顺延 {worst.deferred} 次，净收益 {worst.net:.2%}。止损只触发下一次开盘的委托。该组期末未平仓 {daily.open} 笔。</p>
    <details><summary>模型、成交与退出规则</summary>
    <p>复用历史初筛每天 200 只候选，轮换抽取持仓日。用信号日行业和量价信息、当日市场、个股涨跌、
    持仓浮盈和回吐等 {len(meta['features'])} 项特征。两个独立的 LightGBM 模型分别预测多持一天收益和三日风险。
    收益标签在正负 20% 处截尾，账户按实际模拟收益。滚动 {len(meta['windows'])} 个窗口，每 20 日重训，
    只使用窗口开始前已兑现的标签。最终拟合 {meta['rows']:,} 条持仓样本，最终模型没有参与历史评分。</p>
    <ul><li>基准采用 V7.2 顺势留三分之一。复核组只否决原规则准备续持的部分。
    提前止损组在第 3 日起浮亏、风险高且预计续持收益非正时加速退出。</li>
    <li>管理剩余三分之一和整笔止盈两组先等待收盘浮盈达 1%，随后在普跌、强股瓦解或模型发出退出条件时卖出。</li>
    <li>逐日退出组从买入日收盘开始，预计多持一天收益不大于零或三日风险估计达到 15% 就退出。另设只使用其中一个条件的对照。</li>
    <li>所有组保留浮亏 5% 和 20 日到期，收盘发信号，下一交易日开盘执行。未模拟冲击、排队或最低佣金。
    同一笔买入的多次卖出合并计算，胜率只统计完全平仓交易，未平仓按收盘市值计入净值。</li></ul></details>
    <p><a href="summary.csv">全部对照</a>　<a href="regimes.csv">按市场环境复核</a>　<a href="daily.csv">每日状态</a></p>""")
    print(root/'index.html')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('all','train','compare'))
    mode = p.parse_args().mode
    info = source_info()
    if mode != 'compare':
        train(info)
    if mode != 'train':
        compare(info)
