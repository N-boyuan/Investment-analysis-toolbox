"""V7.2 报告。比较配对净值变化、信号日市场状态与完整买卖交易。"""
import numpy as np
import pandas as pd

from engine.reporting import csv, write_page, chart
from engine.ranking import folder
from engine.sector_data import source_info
from engine.regime import CASES, evaluate


def paired_range(candidate, base):
    """同步抽取两条净值曲线的 20 日连续收益块，保留市场冲击的相关性。"""
    levels = np.array([candidate, base])
    returns = np.diff(np.log(levels), axis=1)
    n = returns.shape[1]
    starts = np.random.default_rng(72).integers(n, size=(2000, (n+19)//20))
    idx = ((starts[:, :, None] + np.arange(20)) % n).reshape(len(starts), -1)[:, :n]
    a, b = np.exp(returns[:, idx].sum(axis=2))
    return np.quantile((a - b) * 100, [.025, .975])


def report(info, cases, result, groups, curves, daily):
    root = folder(info, 'report') / 'regime'
    detail = folder(info, 'detail') / 'regime'
    full, early, late, stress = [result[result.period == p].set_index('key')
                                  for p in ('full', 'early', 'late', 'stress')]
    base, chosen, protected = (full.loc[k] for k in ['base', 'confirm', 'protect'])
    low, high = paired_range(curves['confirm'], curves['base'])
    selected = ['base', 'mood', 'protect', 'confirm', 'confirm_half', 'run']
    latest = daily.iloc[-1]
    lines = [(label, color, curves[k]) for k, label, color in (
        ('base', '原规则', '#67748e'), ('confirm', '顺势留三分之一', '#037865'),
        ('run', '强股全部续持', '#bd6836'))]

    def table(rows):
        return pd.DataFrame(rows).to_html(escape=False, index=False, border=0)

    def link(k, file, text):
        path = (detail/k/file).relative_to(root, walk_up=True).as_posix()
        return f'<a href="{path}">{text}</a>'

    def pct(v):
        return f'{v:.2%}' if pd.notna(v) else '—'

    def ratio(v):
        return f'{v:.2f}' if pd.notna(v) else '—'

    def row(k):
        r = full.loc[k]
        return {'方案':cases[k][0], '逐笔胜率':pct(r.win), '后段胜率':pct(late.loc[k,'win']),
                '盈亏比':ratio(r.payoff), '单笔均值':pct(r['mean']), '账户收益':pct(r.total),
                '年化夏普':ratio(r.sharpe),
                '最大回撤':pct(r.dd), '高成本收益':pct(stress.loc[k,'total'])}

    def risks(k):
        r = full.loc[k]
        parts = link(k, 'legs.csv', '分批') if cases[k][1].intersection({'half', 'third'}) else ''
        return {'方案':cases[k][0], '赚时均值':pct(r.mean_gain), '亏时均值':pct(r.mean_loss),
                '最差一笔':pct(r.worst), '批次胜率':pct(r.day_win), '平均仓位':pct(r.exposure),
                '平仓明细':link(k, 'trades.csv', f'{r.closed:,}'), '复核':link(k, 'nav.csv', '净值')+' '+parts}

    def segment(title, frame):
        r, b = frame.loc['confirm'], frame.loc['base']
        return {'期间':title, '信号日期':f"{r['first']} 至 {r['last']}",
                '盈利 / 平仓':f'{r.wins:,} / {r.closed:,}', '原胜率':pct(b.win), '新胜率':pct(r.win),
                '原账户收益':pct(b.total), '新账户收益':pct(r.total), '新回撤':pct(r.dd),
                '年化夏普（原→新）':f'{ratio(b.sharpe)} → {ratio(r.sharpe)}'}

    states = groups[groups.key=='confirm'].set_index('state')
    original = groups[groups.key=='base'].set_index('state')
    by_state = []
    for state in ['普涨','结构强势','震荡分化','弱势','强股瓦解','普跌']:
        if state not in states.index:
            continue
        a, b = original.loc[state], states.loc[state]
        by_state.append({'信号日状态':state, '天数':b.sessions, '成交日数（原→新）':f'{a.traded} → {b.traded}',
                         '新平仓数':b.closed, '原胜率':pct(a.win), '新胜率':pct(b.win),
                         '原收益贡献':pct(a.contribution), '新收益贡献':pct(b.contribution)})

    legs = pd.read_csv(detail/'confirm'/'legs.csv')
    pieces = legs[legs.status=='closed'].groupby(['signal','code']).sell.nunique()
    split_count = int(pieces.gt(1).sum())
    # 相同日期和代码的交易直接对照。账户现金约束可能改变实际成交股数，不能直接累加收益率。
    def closed(key):
        tr = pd.read_csv(detail/key/'trades.csv')
        return tr[tr.status=='closed'].set_index(['signal','code'])['net']
    changed = pieces[pieces.gt(1)].index
    diff = (closed('confirm') - closed('protect')).reindex(changed).dropna().round(8)
    matched = (f'其中 {len(diff)} 笔能在防护组找到同日同股的完整交易。分批后 {diff.gt(0).sum()} 笔改善、'
               f'{diff.lt(0).sum()} 笔下降、{diff.eq(0).sum()} 笔持平。单笔收益率变化均值 {diff.mean()*100:+.2f} 个百分点，'
               f'中位数 {diff.median()*100:+.2f} 个百分点。') if len(diff) else '没有可配对的分批交易。'
    levels = pd.DataFrame({k:curves[k] for k in ('base','protect','confirm')},
                          index=daily.day.to_numpy())
    month = levels.pct_change().fillna(0).add(1).groupby(levels.index.str[:7]).prod().sub(1)
    month['delta'] = month['confirm'] - month['base']
    csv(root/'months.csv', month.rename_axis('month').reset_index())
    monthly = [{'月份':i, '原规则':pct(r.base), '环境＋一字过滤':pct(r.protect),
                '顺势留三分之一':pct(r.confirm), '相差（百分点）':f'{r.delta*100:+.2f}'}
               for i, r in month.iterrows()]
    uncertainty = '区间跨过零，尚不能排除收益改善源于样本波动。' if low <= 0 <= high else ''
    write_page(root/'index.html', 'V7.2 · 市场环境与分批止盈', f"""
    <style>body{{max-width:1140px}}summary{{cursor:pointer;color:#066d64;font-weight:bold;padding:10px 0}}
    details{{border-top:1px solid #dce5ed;margin:14px 0}}h1{{font-size:28px}}td{{overflow-wrap:anywhere}}
    @media(max-width:720px){{body{{margin:16px auto}}h1{{font-size:22px}}tr{{display:block}}td{{display:flex}}}}</style>
    <p>沪深合格池 · {chosen['first']} 至 {chosen['last']} 发出信号 · 净值截至 {chosen['asof']} · 历史模拟</p>
    <aside><b>顺势留三分之一</b> 的账户收益 {chosen.total:+.2%}，原规则 {base.total:+.2%}。
    年化夏普比率从 {ratio(base.sharpe)} 变为 {ratio(chosen.sharpe)}，高成本下为 {ratio(stress.loc['confirm','sharpe'])}。
    平均盈利 {chosen.mean_gain:+.2%}，平均亏损 {chosen.mean_loss:.2%}，盈亏比从 {base.payoff:.2f} 变为 {chosen.payoff:.2f}。
    全期逐笔胜率 {chosen.win:.2%}，后段 {late.loc['confirm','win']:.2%}。这段历史已反复用于研究，尚不能证明胜率能稳定达到 80%。</aside>
    <h2>01　账户收益来自哪里</h2>
    {table([row(k) for k in selected])}
    <p>年化夏普衡量每单位账户波动对应的超额收益。沿用 V7 口径，无风险利率取零，
    将扣费后的账户日收益率均值除以样本标准差，再乘以 √250。包含空仓日，波动为零时显示横线。短期分段的年化结果容易受少数交易日影响。</p>
    <p>按表中顺序逐步加入环境减仓、一字跌停过滤、顺势分批退出，账户收益分别变化
    {(full.loc['mood','total']-base.total)*100:+.2f}、{(protected.total-full.loc['mood','total'])*100:+.2f}、
    {(chosen.total-protected.total)*100:+.2f} 个百分点。分解顺序会影响归因。最后两行用于比较留仓比例和放宽续持条件的影响。</p>
    {chart(lines)}
    <p>横轴从 {daily.day.iloc[0]} 到 {latest.day}，纵轴为扣费净值。初始资金 500 万元，五批轮换，往返成本 0.10%，高成本重跑为 0.30%。</p>
    <h2>02　分段与稳定性</h2>
    {table([segment('前段',early),segment('后段',late),segment('全期',full)])}
    <p>分段各自从空仓启动，前段预留退出期，后段为最后 80 个信号日。全期有 {chosen.days} 个信号日实际成交，
    {split_count} 笔买入分不同日期卖完，期末未平仓 {chosen.open} 笔。全期胜率按信号日分块重采样的 95% 区间为
    {chosen.lo:.2%} 至 {chosen.hi:.2%}。配对重采样两条净值曲线，账户收益差的 95% 区间为 {low:+.2f} 至 {high:+.2f} 个百分点。</p>
    <p>{uncertainty}两项均按连续 20 日循环抽取 2,000 次，保留同日交易的相关性。区间只度量历史波动，未计入反复选择规则的偏差。</p>
    <details><summary>逐月复核账户收益</summary>{table(monthly)}
    <p>按自然月复合当日净值变化，首尾月份可能不完整。最后一段只等待原持仓退出。<a href="months.csv">下载逐月数据</a></p></details>
    <h2>03　哪类行情更适合这套模型</h2>
    {table(by_state)}
    <p>按买入信号日分组，以已平仓净盈亏金额除以初始资金算贡献。交易金额不同，逐笔平均为正也可能拖累账户。
    成交日少的分组仅作观察。无成交时胜率留空，贡献为零。强股集中是量价现象，不能确认机构抱团。</p>
    <aside>{latest.day} 的环境为 <b>{latest.state}</b>。上涨占比 {latest.up:.2%}，站上 MA20 占比 {latest.ma20:.2%}，
    跌幅至少 5% 的占比 {latest['tail']:.2%}，昨日强股今日等权涨跌幅 {latest.leader:+.2%}。最后 21 个交易日只观察存量退出和环境，不再开新仓。</aside>
    <details><summary>市场状态与交易规则</summary>
    <p>昨日 20 日涨幅前一成股票中，若其平均涨幅至少 10%、领先市场中位数至少 10 个百分点、成交额占比至少 18%，则标记强股集中。
    今日用该组仍合格的股票计算表现。按下列次序匹配第一项。</p>
    <ol><li>强股瓦解。昨日集中，今日上涨不足 40%，强股平均跌至少 2% 且跑输市场至少 1 个百分点。</li>
    <li>普跌。上涨不足 25% 或跌幅至少 5% 的股票占比达到 10%。</li>
    <li>普涨。至少 55% 站上 MA20 且至少 60% 上涨。</li>
    <li>结构强势。昨日集中，今日强股上涨、跑赢市场，且站上 MA20 的比例不足 55%。</li>
    <li>其余日期中站上 MA20 不足 35% 归弱势，剩余归震荡分化。</li></ol>
    <p>原规则沿用 V7.1 滚动排名和 V6 动态开仓。环境减仓组在强股瓦解时暂停新增，普跌时新增金额减半。
    防护组再排除信号日一字跌停的股票，资金留现金。未使用未来 ST 名单，也未接公告过滤。</p>
    <p>原仓收盘浮盈达到 1% 发出止盈信号，亏损达到 5% 或满 20 日退出。顺势组仅在首次达到止盈线时市场普涨或结构强势、
    个股当日上涨且收盘位于当日振幅上三分之一时保留约三分之一，按整批向下取整。若不足一批则全部卖出。
    保留部分相对最高收盘浮盈回吐达到 1 个百分点与峰值浮盈的三分之一两者中较大者，或市场普跌、强股瓦解时退出。仍受止损和到期约束。</p>
    <p>全部判断用收盘数据，下一交易日开盘撮合。买入受阻取消，卖出受阻逐日重试，首次退出原因不因顺延而改变。
    未模拟排队、冲击和最低佣金。净值含未平仓市值，净收益严格为正才算赢。一笔买入合并所有卖出，最后一次成交才算平仓。</p></details>
    <h2>04　单笔风险与交易明细</h2>
    <p>顺势留三分之一组有 {split_count} 笔分不同日期卖出。{matched}对照按交易等权计算，仓位及现金周转差异另体现在账户收益里。</p>
    {table([risks(k) for k in selected])}
    <p>批次胜率按同一信号日已平仓交易的平均净收益是否为正计算。点击平仓笔数查看交易，分批链接列出子仓卖出时间和价格。</p>
    <details><summary>展开全部 {len(cases)} 组对照与明细</summary>
    <p>“强股续持”允许达标强股在非普跌、非瓦解时继续持仓。“顺势”进一步要求普涨或结构强势。
    “厚浮盈”要求首次达标时已浮盈至少 3%。“控亏”改成亏损 4% 或第 10 日起仍未盈利退出。“三项”为环境、续持和控亏。</p>
    {table([row(k) for k in cases])}{table([risks(k) for k in cases])}</details>
    <p><a href="summary.csv">全部分段</a>　<a href="regimes.csv">各环境对照</a>　<a href="daily.csv">每日环境</a></p>""")
    print(root/'index.html')


if __name__ == '__main__':
    info = source_info()
    report(info, CASES, *evaluate(info))
