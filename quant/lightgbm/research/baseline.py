"""多周期基准。python -m research.baseline score 或 all。"""
import argparse
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from engine import factors
from engine.dataset import refresh
from engine.sector_data import today_pool, FEATURES, digest, source_info
from engine.reporting import write_page, csv, save_json, outcome_section, chart
from engine.candidates import out, report_dir, ledger_dir, train, PRIMARY, predict
from engine.execution import evaluate, read_predictions, COST, outcome_stats

REGIMES = {'fixed':'固定模型','rolling':'滚动重训'}
MODES = {'50':'每天 50 只','market':'市场过滤','adaptive':'市场过滤 + 动态数量'}


def score(info,end):
    """主方案用五日全量模型。历史排序质量仅从已兑现的滚动预测计算。"""
    root = report_dir(info)
    model_dir = out(info)
    p,m = read_predictions(info,PRIMARY)
    path = model_dir/'stage1.txt'
    if digest(path)!=m['stage1'] or m['features']!=factors.NAMES:
        raise ValueError('初筛模型或特征不匹配')
    first = lgb.Booster(model_str=path.read_text())
    models = {}
    for key,sha in m['hashes'].items():
        file = model_dir/f'h{PRIMARY}_{key}.txt'
        if digest(file)!=sha:
            raise ValueError('模型校验失败')
        models[key] = lgb.Booster(model_str=file.read_text())
    day,pool = today_pool(end)
    if day<info['asof']:
        raise ValueError('评分日期不得早于训练截止时间')
    pool = pool.sort_values('code').reset_index(drop=True)
    ok = pool.reason.eq('')
    x = pool.loc[ok,FEATURES].fillna(0).to_numpy(dtype=np.float32)
    raw = first.predict(x,num_threads=6)
    if len(x)<200 or not np.isfinite(raw).all():
        raise ValueError('候选不足或初筛分数异常')
    ids = np.argsort(-raw,kind='stable')[:200]
    z = factors.features(x,ids,raw[ids])
    values,risk = predict(models,z)
    pos = np.flatnonzero(ok)[ids]
    rows = pool[['code','name','sector','reason']].copy()
    rows['day'] = day
    rows.loc[ok,'first'] = raw
    rows['rank1'] = rows['first'].rank(ascending=False,method='first').astype('Int64')
    rows.loc[pos,'score'] = values
    rows.loc[pos,'risk'] = risk
    rows = rows.sort_values(['score','rank1','code'],ascending=[False,True,True]).reset_index(drop=True)
    rows.loc[:199,'rank2'] = np.arange(1,201)
    dest = root/'rankings'/day
    csv(dest/'scores.csv',rows)
    save_json(dest/'metadata.json',dict(day=day,quality_asof=info['asof'],holding=PRIMARY,eligible=int(ok.sum()),total=len(rows)))
    view = rows.head(200)[['rank2','name','code','sector','rank1','score','risk']].copy()
    view['risk'] = view.risk.map('{:.2%}'.format)
    view['rank2'] = view.rank2.astype(int)
    view.columns = ['重排','名称','代码','申万三级','初筛','综合分','风险估计']
    content = view.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}',na_rep='—')
    write_page(dest/'index.html','V6 · 五日标的评分',f'<p>{day} 收盘 · {len(pool):,} 只股票 · {int(ok.sum()):,} 只合格 · 前 200 只重排</p><p>只提供评分和排名，不判断是否建仓或仓位。评分不等于收益或胜率，仅供研究。</p><p><a href="scores.csv">全量评分</a></p>{content}')
    print(day,'可评',len(x),'只；仅评分和排名')
    print(dest/'index.html')


def matched(nav,goal):
    """事后等仓位诊断。保持基准每日交易路径，分配一部分初始资本给无息现金。"""
    lo,hi = 0.,1.
    for _ in range(50):
        w = (lo+hi)/2
        curve = 1-w+w*nav.nav
        exposure = (w*nav.nav*nav.exposure/curve).mean()
        if exposure<goal:
            lo = w
        else:
            hi = w
    return curve,exposure


def report(info):
    root = report_dir(info)
    ledgers = ledger_dir(info)
    if not (root/'summary.csv').is_file() or not ledgers.is_dir():
        raise FileNotFoundError('缺少回测汇总或交易明细，请先运行 python -m research.baseline compare')
    outcomes = outcome_stats(info)
    data = pd.read_csv(root/'summary.csv')
    main = data[np.isclose(data.cost,COST)].copy()
    diagnostics,sections = [],[]
    for regime,name in REGIMES.items():
        block = main[main.regime==regime]
        lines = []
        for mode,color in [('50','#667895'),('market','#b5680f'),('adaptive','#027669')]:
            nav = pd.read_csv(ledgers/f'{regime}-5-{mode}'/'nav.csv')
            lines.append((MODES[mode],color,nav.nav))
            if mode=='50':
                baseline = nav
        target = block[(block.h==5)&(block['mode']=='adaptive')].iloc[0]
        curve,avg = matched(baseline,target.exposure)
        diagnostics.append(dict(regime=regime,exposure=avg,total=curve.iloc[-1]-1,dd=(curve/curve.cummax()-1).min()))
        lines.append(('等仓位现金对照','#9259c5',curve))
        adaptive = ledgers/f'{regime}-5-adaptive'
        signals = pd.read_csv(adaptive/'signals.csv')
        tab = block[['h','mode','total','dd','exposure','skipped','closed','win']].copy()
        tab['mode'] = tab['mode'].map(MODES)
        for col in ['total','dd','exposure','win']:
            tab[col] = tab[col].map('{:.2%}'.format)
        tab.columns = ['持有天数','规则','累计净收益','最大回撤','平均仓位','不新开批次','闭合笔数','逐笔胜率']
        details = adaptive.relative_to(root,walk_up=True).as_posix()
        sections.append(f"""<h2>{name} · 五日净值</h2>{chart(lines)}
        <p>{nav.day.iloc[0]} 至 {nav.day.iloc[-1]}，收盘估值。动态方案平均仓位 {target.exposure:.2%}。
        每天 50 只的净值路径配入无息现金，事后匹配该平均仓位，累计收益 {curve.iloc[-1]-1:+.2%}。
        这是诊断对照，事前无法知道验证期平均仓位。</p>
        <p>235 个信号日中，有 {target.skipped} 日未新增仓位。各批次按原定计划退出。逐笔胜率 {target.win:.2%}，单笔净收益均值 {target['mean']:.3%}。
        <a href="{details}/signals.csv">信号</a>　<a href="{details}/trades.csv">交易与拒单</a>　<a href="{details}/nav.csv">净值</a></p>
        {tab.to_html(index=False,border=0)}""")
    csv(root/'matched.csv',pd.DataFrame(diagnostics))
    sensitivity = data[(data.h==5)&(data['mode']=='adaptive')].pivot(index='regime',columns='cost',values='total')
    sensitivity.index = sensitivity.index.map(REGIMES)
    sensitivity.columns = [f'往返 {c:.2%}' for c in sensitivity.columns]
    sensitivity = sensitivity.rename_axis('五日主方案').reset_index()
    windows = pd.read_csv(root/'windows.csv')
    w = windows[windows.h==5].copy()
    w = w[['train_days','rows','last_signal','last_exit','first','last']]
    w.columns = ['训练日','有效样本','最后训练信号','兑现截止','验证开始','验证结束']
    pages = sorted((root/'rankings').glob('*/index.html'))
    link = f'<a href="rankings/{pages[-1].parent.name}/index.html">最近评分</a>' if pages else ''
    write_page(root/'index.html','V6 · 市场环境与持股周期',f"""
    <p>{signals.day.iloc[0]} 至 {signals.day.iloc[-1]}　·　235 个共同信号日　·　4 个周期　·　{link}</p>
    <aside>主方案固定为持有 5 日。固定模型的两个阶段都只用 2025-12-19 及以前已兑现的标签训练。
    滚动模型每 20 日重新训练，第一轮相同。两组均允许依据当时已知的市场广度和历史排序质量调整新仓。最后全量拟合的模型只供后续评分。</aside>
    <p><a href="#outcomes">查看风险及评分分档</a>　<a href="outcomes.csv">下载分档统计</a></p>
    <h2>规则与成交假设</h2>
    <p>第一阶段在全市场按五日收益分位初筛，选 200 只。第二阶段对 1、3、5、10 日分别预测候选内收益分位和到期亏损至少 5% 的风险，按分位预测减 0.5 倍风险估计排序。</p>
    <p>每天 50 只作为基准。市场过滤方案在合格池站上 MA20 不足 35% 或当日跌幅至少 5% 的个股占比达到 10% 时暂停新仓。
    其余日期站上 MA20 比例不足 50% 时只用半批资金，达到 50% 时用整批。</p>
    <p>动态方案还查看最近 60 个已兑现信号日的候选池平均 Rank IC。少于 20 个有效日取 50 只。
    IC ≤ −0.05 暂停，其他负值取 50 只，0 至 0.03 以下取 20 只，0.03 至 0.06 以下取 10 只，≥ 0.06 取 5 只。
    新批次为零时，账户可能仍有此前批次。</p>
    <p>模拟本金 500 万元，持有 H 日就分 H 份轮换。按 T 收盘定量，普通股票按 100 股、科创板按 200 股整批简化，
    T+1 开盘买，T+1+H 开盘卖。买入停牌、ST、开盘涨停、现金或整批数量不足时取消，卖出受阻顺延。
    除权用参考前收衔接，未平仓按最近有效收盘估值。默认往返扣 0.10%，买卖各半，未模拟逐笔排队、冲击或最低佣金。限价为项目日线估算。</p>
    {''.join(sections)}
    <h2>累计净收益对往返成本的敏感性</h2>{sensitivity.to_html(index=False,border=0,float_format=lambda v:f'{v:+.2%}')}
    {outcome_section(outcomes)}
    <h2>五日模型的训练与验证边界</h2>
    <p>固定训练只使用第一行的训练集，并把同一模型用于后续全部日期。滚动训练使用每行各自的训练集。最后一轮仅取 15 个共同信号日。历史窗口与旧实验重叠，不能替代新增行情验证。</p>
    {w.to_html(index=False,border=0)}
    <p><a href="windows.csv">四周期训练边界</a>　<a href="summary.csv">全部 72 组结果</a>　<a href="matched.csv">等仓位对照</a></p>""")
    print(root/'index.html',diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['sources','dataset','train','compare','score','report','all'])
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    if args.mode=='sources':
        from src.data.model_history import download
        from engine.sector_data import SRC
        download(SRC,update_sw=args.refresh)
        return
    if args.mode=='dataset':
        from engine.sector_data import build
        build(date.today(),args.refresh)
        return
    if args.refresh and args.mode!='score':
        parser.error('--refresh 仅供 score 使用')
    info = source_info()
    if args.mode in ('train','all'):
        train(info)
    if args.mode in ('compare','all'):
        evaluate(info)
    if args.mode in ('score','all'):
        end = date.today() if args.mode=='score' else date.fromisoformat(info['asof'])
        score(info,refresh(end,21) if args.refresh else end)
    if args.mode in ('compare','all','report') or (
        args.mode=='score' and (report_dir(info)/'summary.csv').is_file() and ledger_dir(info).is_dir()
    ):
        report(info)


if __name__=='__main__':
    main()
