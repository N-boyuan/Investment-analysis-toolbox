"""V7.4 年度对照。固定市场环境、预算和成交成本，分开比较排序和退出。"""
import argparse
import numpy as np
import pandas as pd

from engine.reporting import csv, write_page, chart
from engine.ranking import folder
from engine.regime import prepare, replay_cases
from research.regime import paired_range
from engine.holding import predictions, lookup, decision, SPLIT, WHOLE
from engine.sector_data import source_info
from engine.risk import checked, THRESHOLD, train
from engine.paths import verify

NAMES = {'v72':'V7.2 分批止盈', 'v73':'V7.3 动态退出', 'v74':'V7.4 风险排序'}
CASES = {key+suffix:(name, SPLIT if key=='v72' else WHOLE)
         for suffix in ('','_10') for key,name in NAMES.items()}


def plan_variants(m, original, p):
    """只按当日 200 个候选的预测值排序。不得用后续可成交性或标签剔除候选。"""
    risk = []
    for t, (before, budget) in enumerate(original):
        ids = np.argsort(-p['score'][t],kind='stable')[:len(before)]
        picked = [m.mapping[c] for c in p['codes'][t,ids]]
        risk.append((picked,budget))
    return {key:[(js[:10] if key.endswith('_10') else js,weight)
                 for js,weight in (risk if key.startswith('v74') else original)] for key in CASES}


def verify_trades(p, log, days):
    """用独立账户的成交复核单股票路径，确保标签与实际模拟退出同口径。"""
    cal = {d:t for t,d in enumerate(days)}
    index = [{c:j for j,c in enumerate(row)} for row in p['codes']]
    for trade in log.loc[log.status=='closed'].itertuples():
        t = cal[trade.signal]
        j = index[t][trade.code]
        assert p['exits'][t,j]==cal[trade.sell]
        np.testing.assert_allclose(p['realized'][t,j],trade.net,atol=1e-8)


def calibration(p, start, stop, log, scores, version):
    # 所有可买入并有结果的前十构成观察组，实际成交另设一组。分母不能混合。
    order = np.argsort(-scores[start:stop],axis=1,kind='stable')[:,:10]
    t = np.repeat(np.arange(start,stop),10)
    j = order.ravel()
    f = pd.DataFrame({key:p[key][t,j] for key in ['codes','win','gain','loss','net','payoff',
                                                  'underwater','realized','low']})
    f['signal'] = p['days'][t].astype('datetime64[D]').astype(str)
    f['rank'] = np.tile(np.arange(1,11),stop-start)
    f['version'] = version
    closed = log.loc[log.status=='closed',['signal','code']]
    f['traded'] = pd.MultiIndex.from_frame(f[['signal','codes']]).isin(pd.MultiIndex.from_frame(closed))
    return f


def compare(info):
    model = checked(info)
    with np.load(model/'rolling.npz') as f:
        p = dict(f)
    hold,_ = predictions(info)
    prepared = prepare(info)
    m,_,original,start,stop = prepared
    np.testing.assert_array_equal(p['days'].astype('datetime64[D]').astype(str),m.days[:-6])
    np.testing.assert_array_equal(p['codes'],hold['codes'])
    forecast = lookup(hold,m)
    def policy(key, market, states, flags):
        method = 'confirm' if key.startswith('v72') else 'daily'
        return decision(method,market,states,flags,forecast)
    result,_,curves,_ = replay_cases(info,prepared,CASES,'risk',policy,
                                    order_sets=plan_variants(m,original,p))
    root = folder(info,'report')/'risk'
    detail = folder(info,'detail')/'risk'
    for key,folder_name,ref in [('v72','regime','confirm'),('v73','hold','daily')]:
        path = root.parent/folder_name/'summary.csv'
        if path.exists():
            old = pd.read_csv(path)
            old = old.loc[old.key==ref].set_index('period')
            new = result.loc[result.key==key].set_index('period')
            cols = ['closed','win','payoff','total','dd','sharpe']
            np.testing.assert_allclose(new[cols],old.loc[new.index,cols],atol=1e-7)
    for k in ('v73','v73_10','v74','v74_10'):
        log = pd.read_csv(detail/k/'trades.csv')
        verify_trades(p, log, m.days)
    with np.load(verify(info)/'rolling.npz') as old:
        np.testing.assert_array_equal(old['codes'],p['codes'])
        score_sets = {'v73':old['win'], 'v74':p['score']}
    frame = pd.concat([calibration(p,start,stop,pd.read_csv(detail/(key+'_10')/'trades.csv'),scores,key)
                       for key,scores in score_sets.items()], ignore_index=True)
    csv(root/'top10.csv',frame)
    report(root,detail,result,curves,frame)
    print(root/'index.html')


def report(root,detail,result,curves,frame):
    full, early, late, stress = [result[result.period==p].set_index('key')
                                 for p in ('full','early','late','stress')]
    base, current = full.loc['v73'], full.loc['v74']
    lo,hi = paired_range(curves['v74'],curves['v73'])

    def table(rows):
        return pd.DataFrame(rows).to_html(index=False,escape=False,border=0)

    def link(k,file,caption):
        path = (detail/k/file).relative_to(root,walk_up=True).as_posix()
        return f'<a href="{path}">{caption}</a>'

    def summary(k):
        r = full.loc[k]
        return {'方案':CASES[k][0], '平仓笔数':link(k,'trades.csv',f'{r.closed:,}'),
                '胜率':f'{r.win:.2%}', '盈亏比':f'{r.payoff:.2f}', '账户收益':f'{r.total:+.2%}',
                '最大回撤':f'{r.dd:.2%}', '年化夏普':f'{r.sharpe:.2f}', '曲线':link(k,'nav.csv','净值')}

    def risks(k):
        r = full.loc[k]
        return {'方案':NAMES[k], '盈利时平均':f'{r.mean_gain:+.2%}','亏损时平均':f'{r.mean_loss:.2%}',
                '单笔均值':f'{r["mean"]:+.2%}', '最差单笔':f'{r.worst:.2%}',
                '净亏≥5%':f'{r["tail"]:.2%}', '平均仓位':f'{r.exposure:.2%}'}

    def stage(k):
        return {'方案':NAMES[k],'前段收益':f'{early.loc[k,"total"]:+.2%}',
                '后段收益':f'{late.loc[k,"total"]:+.2%}', '后段胜率':f'{late.loc[k,"win"]:.2%}',
                '后段夏普':f'{late.loc[k,"sharpe"]:.2f}', '高成本收益':f'{stress.loc[k,"total"]:+.2%}',
                '高成本夏普':f'{stress.loc[k,"sharpe"]:.2f}'}

    def group(name, block):
        g = block.dropna(subset=['realized','low'])
        return {'排名与样本':name, '有效数':f'{len(g):,}', '预测胜率':f'{g.win.mean():.2%}',
                '实际胜率':f'{g.realized.gt(0).mean():.2%}', '预测净收益':f'{g.net.mean():+.2%}',
                '实际净收益':f'{g.realized.mean():+.2%}', '预测浮亏概率':f'{g.underwater.mean():.2%}',
                '实际浮亏频率':f'{g.low.round(10).le(-THRESHOLD).mean():.2%}'}

    comparisons = []
    for key in ('v73','v74'):
        f = frame[frame.version==key]
        comparisons.append(group(key.upper().replace('V7','V7.')+' 前十观察',f))
        comparisons.append(group(key.upper().replace('V7','V7.')+' 前十成交',f[f.traded]))
    observed = frame[(frame.version=='v74') & frame.realized.notna()]
    measured = observed.low.round(10).le(-THRESHOLD).mean()
    expected = observed.underwater.mean()
    lines = [(NAMES[k],color,curves[k]) for k,color in zip(NAMES,('#67748e','#037865','#c16a26'))]
    delta = (current.total-base.total)*100
    write_page(root/'index.html','年度回测 · V7.2、V7.3 与 V7.4',f"""
    <style>body{{max-width:1120px;background:#f5f7fa}}h1{{font-size:27px}}h2{{margin:0 0 16px}}
    section{{background:#fff;border:1px solid #dce5ed;border-radius:16px;padding:20px;margin:18px 0}}
    aside strong{{font-size:20px}}td,th{{padding:10px 5px}}tbody tr:hover{{background:#f0f8f6}}
    @media(max-width:850px){{section{{padding:12px}}h1{{font-size:22px}}thead{{display:none}}
    tr{{display:grid;grid-template-columns:1fr 1fr}}td{{display:flex;justify-content:space-between}}
    td:first-child{{grid-column:1/-1;background:#e8f2f5}}td:before{{content:attr(data-name);color:#53677b}}}}
    @media(max-width:480px){{tr{{display:block}}}}</style>
    <p>沪深股票 · {current['first']} 至 {current['asof']} · 最后信号日 {current['last']} · 历史模拟</p>
    <aside><strong>V7.4 账户收益 {current.total:+.2%}，年化夏普 {current.sharpe:.2f}</strong><br>
    与同样逐日判断退出的 V7.3 相比，账户收益相差 {delta:+.2f} 个百分点，
    盈利单平均收益从 {base.mean_gain:.2%} 变为 {current.mean_gain:.2%}，亏损单平均收益从 {base.mean_loss:.2%} 变为 {current.mean_loss:.2%}。
    V7.4 前十观察组预测浮亏风险 {expected:.2%}，实际发生率 {measured:.2%}。</aside>
    <section><h2>01　沿用原有动态选股数量</h2>
    {table([summary(k) for k in NAMES])}
    <p>同一初始资金 500 万元，五批轮换，往返费用 0.10%。买入信号日收盘后确定次日计划，开盘成交。
    保留动态选股数量、市场减仓和一字跌停过滤。持仓占用资金、整手取整及拒单可能改变实际笔数。
    末尾预留 21 个交易日处理持仓，期间不再开新仓。</p>
    {chart(lines).replace('五日模型累计净值','三版策略累计净值')}
    <p>横轴为 {current['first']} 至 {current['asof']} 的交易日，纵轴为扣费净值。点击平仓笔数可查交易记录。</p>
    {table([risks(k) for k in NAMES])}</section>
    <section><h2>02　每批最多选十只</h2>
    {table([summary(k+'_10') for k in NAMES])}
    <p>仅把当日计划数量上限设为 10，原来暂停的日期继续暂停，计划 5 只时仍取 5 只。
    新增总预算保持不变，单股分配金额因此可能更高。没有按未来成交情况补选股票。</p></section>
    <section><h2>03　盈利预测与浮亏达到 5% 的风险</h2>
    {table(comparisons)}
    <p>预测列均由 V7.4 在信号日计算，V7.3 和 V7.4 分别按原排名与新排名选取前十。观察组含暂停开仓日，
    假设逐只尝试买入。成交组仅统计每批最多十只的实际模拟平仓。仅保留可买入、观察期内已完成退出且行情有效的样本，
    每笔等权。净收益列为逐笔平均值。若持仓期间的日内最低价或卖出开盘价相对买价下跌至少 5%，
    记为一次浮亏事件。该指标与账户最大回撤分开统计。</p>
    <p>盈利和浮亏可以同时发生。概率估计未经独立校准，实际与预测的差距不能直接当作下一次的修正系数。
    <a href="top10.csv">查看逐日预测及实现值</a></p></section>
    <section><h2>04　分段与压力测试</h2>
    {table([stage(k) for k in NAMES])}
    <p>前后段独立起始，前段预留退出期，后段取最后 80 个信号日。高成本重跑按往返 0.30%。
    对 V7.4 和 V7.3 主对照净值按连续 20 个交易日配对抽样 2,000 次，收益差的 95% 区间为
    {lo:+.2f} 至 {hi:+.2f} 个百分点。这段历史已用于研究，不能独立验证未来收益。</p></section>
    <section><h2>05　规则和口径</h2>
    <p>V7.2 按原排名选择，达标后按市场与个股强弱决定是否保留约三分之一。V7.3 用相同排名，
    每日检查多持一天收益和三日风险。V7.4 沿用 V7.3 卖点，在每日初筛 200 只内按净收益、盈利概率、
    盈亏比和低浮亏风险分别以 40%、30%、15%、15% 加权各项分位。</p>
    <p>预测每 20 个交易日滚动重训，只使用当时已结束的持仓路径，另留满 20 日观察期。
    止损 5% 或 20 日到期触发下一开盘卖出。买入受阻取消，卖出受阻顺延。未模拟排队、最低佣金和冲击成本。</p>
    <p>胜率按已平仓买单正收益占比，分次卖出合并计算。盈亏比为平均盈利率除以平均亏损率绝对值。
    账户收益包含未平仓估值，最大回撤按收盘账户净值相对先前峰值计算。夏普取扣费日收益均值除以样本标准差再乘 √250，
    包含空仓日，无风险利率取零。</p>
    <p><a href="summary.csv">全部对照</a>　<a href="regimes.csv">市场环境</a>　<a href="daily.csv">逐日状态</a></p></section>""")


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['train','compare','all'])
    mode = p.parse_args().mode
    info = source_info()
    if mode!='compare':
        train(info)
    if mode!='train':
        compare(info)
