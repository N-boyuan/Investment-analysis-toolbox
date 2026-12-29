"""V7.1 固定历史开仓计划，验证路径标签、提前落袋及亏损尾部。"""
import argparse
from datetime import date
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from engine.dataset import refresh
from engine.sector_data import source_info
from engine.execution import Market, plans, simulate, CASH, COST, summarize
from engine.ranking import folder, load_predictions
from research.ranking import context, exit_rule
from engine.paths import verify, train, prepare, PROFIT, FLOOR, MAX_AGE, score, when
from engine.reporting import csv,write_page

# 前段试验的全部阈值组合也保留，避免只展示高胜率组。每行是止盈、止损、最大持有日数。
RULES = {
    'five':None,'recovery':None,'short':(.01,-.05,5),'ten':(.01,-.05,10),
    'target':(PROFIT,FLOOR,MAX_AGE),'wide':(.01,-.08,20),'no_stop':(.01,-np.inf,20),
    'growth':(.02,-.05,10),'fast':(.005,-.05,10),'loose':(.005,-.08,20)
}
EXPERIMENTS = {'path':'路径胜率重排','blend':'综合重排','positive':'预期收益过滤'}
# 第二轮仅检验已冻结的排名在不同退出条件下的敏感性，不用后段成绩重新拟合。
EXTRA = {
    'path_five':('path',None,'路径重排 · 固定五日'),
    'path_fast':('path',RULES['fast'],'路径重排 · 快速退出'),
    'blend_fast':('blend',RULES['fast'],'综合重排 · 快速退出'),
    'path_half':('path',(.005,-.05,20),'路径重排 · 低止盈线'),
    'blend_half':('blend',(.005,-.05,20),'综合重排 · 低止盈线')
}
NAMES = {'five':'V6 固定五日','recovery':'V7 弱转强延长',**EXPERIMENTS,
         **{k:v[2] for k,v in EXTRA.items()}}


def name(key):
    if key in NAMES:
        return NAMES[key]
    gain,loss,age = RULES[key]
    return f'{gain:.1%} / '+('无' if not np.isfinite(loss) else f'{loss:.0%}')+f' / {age} 日'


def compare(info):
    path = verify(info)
    with np.load(path/'rolling.npz') as raw:
        g = dict(raw)
    a = load_predictions(info)
    np.testing.assert_array_equal(g['days'],a['days'])
    np.testing.assert_array_equal(g['codes'],a['codes'])
    m = Market(info)
    x = context(info,m,a['days'])
    stop = len(m.days)-MAX_AGE-1
    start = int(np.searchsorted(m.days,str((pd.Timestamp(info['asof'])-pd.DateOffset(years=1)
                                            +pd.Timedelta(days=1)).date())))
    cut = stop-80
    _,orders = plans(m,dict(a,scores=a['base']),5,False,'adaptive',count=stop)
    root = folder(info,'report')/'win'
    heading = [*RULES,*EXPERIMENTS,*EXTRA]
    cal = {d:i for i,d in enumerate(m.days)}
    indexes = [{code:i for i,code in enumerate(row)} for row in a['codes']]
    results = []
    for key in heading:
        method,rule,_ = EXTRA.get(key,(key,RULES.get(key,RULES['target']),None))
        decide = (exit_rule('recovery',m,x,None) if key=='recovery' else
                  None if rule is None else when(rule))
        run = []
        for t,(original,weight) in enumerate(orders):
            js = original
            if method in EXPERIMENTS and js:
                codes = a['codes'][t]
                if method=='positive':
                    js = [j for j in original if g['net'][t,indexes[t][m.code[j]]]>0]
                    weight *= len(js)/len(original)
                else:
                    score = g['win'][t]
                    if method=='blend':
                        score = (2*rankdata(score)+rankdata(g['net'][t])+rankdata(a['base'][t]))
                    ids = np.argsort(-score,kind='stable')[:len(original)]
                    js = [m.mapping[c] for c in codes[ids]]
            run.append((js,weight))
        # 全段、探索段和后段均从空仓开始。前段末留出完整持仓和卖出窗口。
        for section,left,right,end in [('full',start,stop,len(m.days)),('stress',start,stop,len(m.days)),
                                       ('early',start,cut-MAX_AGE-1,cut),('late',cut,stop,len(m.days))]:
            plan = [([],0.)]*left+run[left:right]
            fee = .003 if section=='stress' else COST
            stats,nav,log = simulate(m,plan,5,fee,exit_rule=decide)
            curve = nav.iloc[left:end]
            # 只按本段最后一个收盘可见的信息计数，遇到顺延的仓位记为浮动市值。
            if end<len(m.days):
                later = log.sell.notna()&(log.sell>=m.days[end])
                log.loc[later,'status']='open'
                log.loc[later,'net']=np.nan
            summary = summarize(log,curve,m.days[left:right])
            results.append(dict(key=key,period=section,cost=fee,first=m.days[left],last=m.days[right-1],
                                asof=m.days[end-1],**summary))
            if section!='full':
                continue
            done = log[log.status=='closed']
            assert (done.buy.map(cal)==done.signal.map(cal)+1).all()
            assert (done.sell.map(cal)-done.buy.map(cal)-done.deferred).between(1,MAX_AGE).all()
            if not summary['open']:
                np.testing.assert_allclose(summary['total'],(done.net*done.paid).sum()/CASH,atol=1e-8)
            if rule==RULES['target']:
                # 单笔路径标签必须能逐笔还原账户的净收益和实际卖出日期。
                for r in done.itertuples():
                    t = cal[r.signal]
                    col = indexes[t][r.code]
                    assert abs(g['ret'][t,col]-r.net)<1e-8 and g['exits'][t,col]==cal[r.sell]
            detail = folder(info,'detail')/'win'/key
            csv(detail/'trades.csv',log)
            csv(detail/'nav.csv',curve)
    df = pd.DataFrame(results)
    csv(root/'summary.csv',df)
    print(df[df.period=='full'][['key','period','closed','win','mean','mean_loss','total','dd','open']].round(5).to_string(index=False))
    return df


def report(info,frame):
    from engine.reporting import chart
    root = folder(info,'report')/'win'
    detail = folder(info,'detail')/'win'
    base,early,late,stress = [frame[frame.period==period].set_index('key')
                             for period in ['full','early','late','stress']]
    path = base.loc['path']
    highest = base.win.idxmax()
    label = {k:name(k) for k in base.index}
    label['target'] = '原排名 · 同一退出'
    label['loose'] = '原排名 · 宽止损'
    label['path'] = '路径胜率重排'
    label['blend'] = '综合重排'
    label['path_five'] = '路径重排 · 固定五日'
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False,escape=False,border=0)
    def scoreline(key):
        r = base.loc[key]
        return {'方案':label[key],'胜率':f'{r.win:.2%}','后段胜率':f'{late.loc[key,"win"]:.2%}',
                '单笔均值':f'{r["mean"]:+.3%}','累计收益':f'{r.total:+.2%}',
                '最大回撤':f'{r.dd:.2%}','高成本收益':f'{stress.loc[key,"total"]:+.2%}'}
    def riskline(key):
        r = base.loc[key]
        link = (detail/key/'trades.csv').relative_to(root,walk_up=True).as_posix()
        return {'方案':label[key],'有成交的信号日':r.days,'批次盈利率':f'{r.day_win:.2%}',
                '赚时均值':f'{r.mean_gain:+.2%}','亏时均值':f'{r.mean_loss:.2%}',
                '净亏至少 5%':f'{r["tail"]:.2%}','最差单笔':f'{r.worst:.2%}',
                '平仓笔数':f'<a href="{link}">{r.closed:,}</a>'}
    traces = [('recovery','#506688'),('target','#b96925'),('path','#00796b'),(highest,'#8853a6')]
    lines = [(label[k],color,pd.read_csv(detail/k/'nav.csv').nav.to_numpy()) for k,color in traces]
    worst = pd.read_csv(detail/'path'/'trades.csv').nsmallest(1,'net').iloc[0]
    stages = []
    for title,block in [('前段',early),('后段',late),('全期',base)]:
        r = block.loc['path']
        stages.append({'区间':title,'信号日':f'{r["first"]} 至 {r["last"]}',
                       '盈利 / 平仓':f'{r.wins:,} / {r.closed:,}','胜率':f'{r.win:.2%}',
                       '单笔净收益':f'{r["mean"]:+.3%}','账户收益':f'{r.total:+.2%}'})
    write_page(root/'index.html','V7.1 · 80% 胜率检验',f"""
    <style>body{{max-width:1140px}}section{{margin:22px 0;padding:16px;border:1px solid #dce5ed;border-radius:12px}}
    h2{{margin-top:22px}} summary{{color:#087667;cursor:pointer;font-weight:bold}}
    @media(max-width:680px){{td{{font-size:12px;display:block}}td:before{{display:block}}section{{padding:6px}}}}</style>
    <p>沪深合格池 · {path['first']} 至 {path['last']} 发出信号 · 估值至 {path['asof']} · 研究回放</p>
    <aside><strong>路径模型全期逐笔胜率 {path.win:.2%}，后段 {late.loc['path','win']:.2%}。</strong>
    全期净收益 {path.total:+.2%}，较 V7 弱转强方案变化 {(path.total-base.loc['recovery','total'])*100:+.2f} 个百分点。
    同样的路径排名固定持有五日，胜率为 {base.loc['path_five','win']:.2%}。不同卖出规则的胜率不能解释为五日上涨概率。</aside>
    <h2>01　拆开看选股与退出</h2>
    {table([scoreline(k) for k in dict.fromkeys(['five','recovery','path_five','target','path','blend',highest])])}
    <p>原排名沿用 V6。相同退出规则为收盘浮盈达到 1%、浮亏达到 5% 或持有满 20 个交易日时决定退出。
    宽止损组将前两项改为 0.5% 和 8%。高成本列按往返 0.30% 重新撮合，其他列按 0.10%。</p>
    <h3>账户净值 · 起点为 1</h3>{chart(lines)}
    <p>横轴为 {path['first']} 至 {path['asof']} 的交易日。曲线包含已平仓损益及未平仓市值。</p>
    <h2>02　路径模型分段复核</h2>{table(stages)}
    <p>前后段各自从空仓开始，沿用当时可见的滚动预测。前段停止发信号后留出完整退出窗口，收益不能直接拼接。
    后段曾用于其他 V7 实验和本轮敏感性检查，不能当作独立盲测。</p>
    <p>全期实际有 {path.days} 个信号日产生已平仓交易。同日标的相关，按连续 20 个信号日分块、循环重采样 2,000 次，
    胜率的第 2.5 至第 97.5 百分位为 {path.lo:.2%} 至 {path.hi:.2%}。这只反映历史波动，不覆盖反复选型的偏差。</p>
    <h2>03　盈利频率和亏损幅度</h2>
    {table([riskline(k) for k in dict.fromkeys(['recovery','target','path','blend',highest])])}
    <p>同一信号日的平仓交易先等权平均，再统计正收益批次占比。净收益大于零才算盈利。点击平仓笔数可查流水。</p>
    <aside>路径模型最差一笔净收益 {worst.net:.2%}，卖出顺延 {worst.deferred} 个交易日。触发条件只决定何时提交委托，实际卖出价无法锁定。
    全期该组未平仓 {path.open} 笔。</aside>
    <section><details><summary>查看 {len(base)} 组完整对照与成交记录</summary>
    <p>数字方案依次表示收盘止盈、止损和最长计划持有天数。快速退出采用 0.5%、−5%、10 日，低止盈线采用 0.5%、−5%、20 日。
    这些是追加的敏感性检查。综合重排按盈利估计、净收益估计、原版评分的名次以 2∶1∶1 合成。预期收益过滤仅保留原名单中净收益估计为正的股票。</p>
    {table([scoreline(k) for k in base.index])}{table([riskline(k) for k in base.index])}</details></section>
    <h2>04　训练与模拟</h2>
    <p>复用全市场初筛和 53 项特征。每 20 个交易日重训。训练只使用已完成最长观察期并且已成交退出的历史候选。
    预测按规则成交后的盈利与净收益，幅度标签截取至正负 20%，账户回放按实际模拟收益。停牌和涨跌停按项目开盘规则处理。</p>
    <p>沿用 V6 动态开仓计划和五份子账户。初始 500 万，收盘判断，下一交易日开盘撮合。买入受阻取消，卖出受阻顺延。
    延期占用的资金不能重复分配。未额外模拟排队与冲击成本。未平仓计入净值，胜率按已平仓笔数计算。</p>
    <p><a href="summary.csv">分段与压力测试 CSV</a></p>""")
    print(root/'index.html')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','compare','score','all'])
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    if args.refresh and args.mode!='score':
        parser.error('--refresh 仅用于 score')
    info = source_info()
    if args.mode in ('train','all'):
        prepare(info)
        train(info)
    if args.mode in ('compare','all'):
        report(info,compare(info))
    if args.mode in ('score','all'):
        end = date.today() if args.mode=='score' else date.fromisoformat(info['asof'])
        score(info,refresh(end,21) if args.refresh else end)
