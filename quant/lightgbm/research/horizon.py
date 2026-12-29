"""动态分散的持仓期限实验。在 quant/lightgbm 下运行 python -m research.horizon train 或 compare。"""
import argparse
import json

import numpy as np
import pandas as pd

from engine import holding, risk
from engine.dataset import ROOT
from engine.execution import CASH, COST, annual_sharpe, simulate
from engine.ranking import folder
from engine.regime import prepare, make_orders, trade_stats
from engine.reporting import chart, csv, write_page
from engine.sector_data import source_info

LIMIT = holding.SHORT_LIMIT
# 持仓模型的训练范围和账户的强制退出日分开，两者混用会夸大延长持有的贡献。
CASES = {
    'v1': ('动态分散 v1', 20, 20),
    'new20': ('新持仓 · 20 日', LIMIT, 20),
    'new30': ('新持仓 · 30 日', LIMIT, 30),
    'step30': ('分段续持 · 30 日', 20, 30),
    'joint30': ('新选股与持仓 · 30 日', LIMIT, LIMIT),
}


def compare(info):
    market, env, original, start, stop = prepare(info)
    states = env.state.tolist()
    calendar = {d:i for i,d in enumerate(market.days)}
    root = folder(info,'report')/'horizon_30'
    risk_dir = risk.checked(info,max_age=LIMIT)
    with np.load(risk_dir/'rolling.npz') as data:
        scores, codes = data['score'], data['codes']
        np.testing.assert_array_equal(data['days'],np.asarray(market.days[:len(codes)],dtype='datetime64[D]'))
    forecasts = {}
    for age in (20,LIMIT):
        pred, _ = holding.predictions(info,max_age=age)
        np.testing.assert_array_equal(pred['codes'],codes)
        assert pred['extra'].shape == pred['risk'].shape == (*codes.shape,age-1)
        forecasts[age] = holding.lookup(pred,market)

    weekly, _ = holding.predictions(info,max_age=LIMIT,min_age=20,horizon=5)
    np.testing.assert_array_equal(weekly['codes'],codes)
    week = holding.lookup(weekly,market)
    # 只读滚动预测。保留原批次预算、数量和市场过滤，联合方案另按风险综合分选股。
    joint = []
    for t,(picks,weight) in enumerate(original):
        top = np.argsort(-scores[t],kind='stable')[:len(picks)]
        joint.append(([market.mapping[c] for c in codes[t,top]],weight))
    results, curves = [], {}
    for key,(name,trained,limit) in CASES.items():
        orders = make_orders(market,joint if key=='joint30' else original,states,holding.WHOLE)
        rule = holding.decision('daily',market,states,holding.WHOLE,forecasts[trained],max_age=limit,
                                weekly_forecast=week if key.startswith('step') else None)
        # 主对照所有信号均预留 30 日及次日开盘。另按原年度信号期盯市，保留未平仓。
        for period,end,fee in [('mature',len(calendar)-LIMIT-1,COST),
                               ('annual',stop,COST),('stress',stop,.003)]:
            assert start < end <= len(orders)
            plan = [([],0.)]*start + orders[start:end]
            stats,nav,log = simulate(market,plan,5,fee,exit_rule=rule)
            nav = nav.iloc[start:]
            done = log.loc[log.status=='closed']
            assert (done.buy.map(calendar)==done.signal.map(calendar)+1).all()
            # 卖出受阻的等待时间不算主动续持，停牌时发出的到期指令也照此核算。
            ages = done.sell.map(calendar)-done.buy.map(calendar)-done.deferred
            assert ages.between(1,limit).all()
            assert nav.exposure.between(-1e-8,1+1e-8).all()
            if not stats['unclosed']:
                np.testing.assert_allclose(stats['total'],(done.paid*done.net).sum()/CASH,atol=1e-8)
            stats.update(trade_stats(done.net))
            stats.update(sharpe=annual_sharpe(nav.nav),avg_age=ages.mean(),max_age=ages.max(),
                         over20=int((ages>20).sum()),
                         expired=int(done.exit_reason.eq('到期').sum()))
            results.append(dict(key=key,name=name,period=period,first=market.days[start],
                                last=market.days[end-1],asof=market.days[-1],cost=fee,**stats))
            if period=='annual':
                curves[key] = nav.nav.to_numpy()
                if key=='v1':
                    check_baseline(results[-1])
            if period!='stress':
                log.loc[done.index,'decision_age'] = ages
                csv(root/period/key/'trades.csv',log)
                csv(root/period/key/'nav.csv',nav)
    market.reject.cache_clear()
    frame = pd.DataFrame(results)
    csv(root/'summary.csv',frame)
    print(frame[['key','period','closed','win','payoff','total','dd','sharpe','avg_age','over20','unclosed']].to_string(index=False))
    report(root,frame,curves)
    print(root/'index.html')


def check_baseline(row):
    """同一批历史数据必须复现已封存的动态分散方案。"""
    path = ROOT/'strategies'/'diversified'/'v1'/'strategy.json'
    ref = json.loads(path.read_text(encoding='utf8'))['baseline']
    if row['asof']==ref['asof']:
        assert (row['first'],row['last'])==(ref['first'],ref['last'])
        keys = ('closed','total','win','payoff','dd','sharpe')
        np.testing.assert_allclose([row[k] for k in keys],[ref[k] for k in keys],atol=1e-8)


def paired_trades(root):
    """只比较两组都有的同一入场，剔除仓位占用造成的不同成交。结果不代表组合收益。"""
    keys = ['signal','code','buy']
    def read(key):
        log = pd.read_csv(root/'annual'/key/'trades.csv')
        filled = log[log.status.eq('closed')].set_index(keys)
        assert filled.index.is_unique
        return filled
    short = read('step30')
    pairs = short.loc[short.decision_age>20,['decision_age','net']].rename(columns={'net':'net30'})
    pairs = pairs.join(read('v1').net.rename('net20'),how='inner')
    csv(root/'paired.csv',pairs.reset_index())
    return pairs


def report(root,frame,curves):
    def group(period):
        return frame[frame.period.eq(period)].set_index('key')
    annual, mature, stress = map(group,['annual','mature','stress'])
    v, short = annual.loc['v1'], annual.loc['step30']
    pairs = paired_trades(root)
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False,border=0,escape=False)
    def metrics(period):
        rows = []
        for k,r in group(period).iterrows():
            rows.append({'方案':r['name'],'平仓':f'<a href="{period}/{k}/trades.csv">{r.closed:,}</a>',
                         '未平仓':r.unclosed,'胜率':f'{r.win:.2%}','盈亏比':f'{r.payoff:.2f}',
                         '账户收益':f'<a href="{period}/{k}/nav.csv">{r.total:+.2%}</a>',
                         '最大回撤':f'{r.dd:.2%}','年化夏普':f'{r.sharpe:.2f}'})
        return table(rows)
    ages = table([{'方案':r['name'],'平均天数':f'{r.avg_age:.1f}','最长天数':r.max_age,
                   '超过 20 日':r.over20,'到期卖出':r.expired,
                   '平均仓位':f'{r.exposure:.2%}','三倍成本收益':f'{stress.loc[k,"total"]:+.2%}'}
                  for k,r in annual.iterrows()])
    matched = table([{'持仓上限':f'{n} 日','等权单笔净收益':f'{pairs[f"net{n}"].mean():+.2%}',
                      '比原交易多赚':int((pairs[f'net{n}']>pairs.net20).sum()) if n>20 else '—',
                      '原盈利转为不盈利':int(((pairs.net20>0)&(pairs[f'net{n}']<=0)).sum()) if n>20 else '—'}
                     for n in (20,30)])
    lines = [(CASES[k][0],c,curves[k]) for k,c in [('v1','#1a527e'),('step30','#087667'),('new30','#bf5a18')]]
    write_page(root/'index.html','动态持仓实验 · 20 与 30 个交易日',f"""
    <style>h1{{font-size:27px}}a{{text-underline-offset:3px}}aside{{line-height:1.9}}
    @media(max-width:680px){{td{{grid-column:1/-1}}}}</style>
    <p>沪深日线　·　信号期 {v['first']} 至 {v['last']}　·　估值至 {v['asof']}　·　研究回测</p>
    <aside>相对动态分散 v1，分段 30 日版的账户收益变化为 {(short.total-v.total)*100:+.2f} 个百分点，
    胜率变化为 {(short.win-v.win)*100:+.2f} 个百分点。分段 30 日版有 {short.over20} 笔超过 20 日。
    原有三个 v1 均未替换。</aside>
    <h2>01　同一年度账户对比</h2>
    <p>前四行使用相同的候选排名和买入计划。最后一行同时重训选股和持仓。点击平仓笔数或账户收益可查看逐笔记录或每日净值。</p>
    {metrics('annual')}
    <h2>02　账户净值与资金占用</h2>
    {chart(lines).replace('五日模型累计净值','持仓期限实验账户净值')}
    <p>横轴为 {v['first']} 至 {v['asof']} 的交易日，纵轴为扣费净值。持仓天数按买入日至首次卖出信号日计算，含买入日，排除卖出受阻后的等待。</p>
    {ages}
    <h2>03　如果同一笔交易提前卖出</h2>
    <p>在分段 30 日方案主动持有超过 20 日的交易中，按信号日、代码和买入日匹配两组共同成交，共 {len(pairs)} 笔，
    来自 {pairs.index.get_level_values('signal').nunique()} 个信号日。其中原版盈利 {int((pairs.net20>0).sum())} 笔。
    <a href="paired.csv">下载配对明细</a></p>
    {matched}
    <p>这是事后选出的续持子集。每笔等权比较，不含资金再利用。账户则按实际可用资金下单，延长持仓还会改变后续买入金额和成交机会。</p>
    <h2>04　为全部信号留足 30 日</h2>
    <p>最后信号日提前到 {mature.iloc[0]['last']}，预留 30 个持仓日和次日开盘。估值终点仍为 {v['asof']}。
    这组用于检查样本末尾的影响，与上面使用相同的历史数据。</p>
    {metrics('mature')}
    <h2>05　怎样读这次实验</h2>
    <p><b>动态分散 v1</b>　每天检查预计多拿一天的增量收益和三日风险，最多 20 日。原模型、行情、账户与交易费用均沿用封存基准。</p>
    <p><b>新持仓</b>　将第 1 至 29 日的状态放入同一批训练样本。比较同一组新权重在第 20 或 30 天强制退出的差别。</p>
    <p><b>分段续持</b>　前 19 天沿用 v1。从第 20 天起，每五个交易日检查一次未来五日相对次日开盘卖出的增量收益，非正则退出。
    每日仍检查收盘止损 5% 和三日风险 15% 两条规则。三日风险指相对次日开盘退出，随后三个开盘卖点中出现至少 5% 下行的模型估计概率。</p>
    <p><b>新选股与持仓</b>　按新持仓模型逐日退出的结果重训四个预测目标。每天在相同的 200 只候选内，按净收益、盈利概率、盈亏比和低浮亏风险的分位分别加权 40%、30%、15%、15%。</p>
    <p>模型每 20 个交易日滚动拟合，只使用已兑现的训练标签。初始资金 500 万元，五批轮换，收盘决定，下一开盘尝试成交。
    受阻卖单顺延。往返成本 0.10%，压力测试 0.30%。净值含未平仓市值。胜率与盈亏比只算平仓，夏普按含空仓日的净值收益年化，按 250 日和零无风险利率计算。</p>
    <p>多次使用同一段历史比较方案，存在选择偏差。未经独立前向验证。<a href="summary.csv">全部统计 CSV</a></p>""")


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['train','compare'])
    info = source_info()
    if parser.parse_args().action=='train':
        holding.train(info,max_age=LIMIT)
        holding.train(info,max_age=LIMIT,min_age=20,horizon=5)
        risk.train(info,max_age=LIMIT)
    compare(info)
