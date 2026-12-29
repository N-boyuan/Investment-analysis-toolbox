"""V7 因子、退出对照及纯排名。用法见 quant/lightgbm/docs/研究命令与产物.md。"""
import argparse
import duckdb
from datetime import date
import numpy as np
import pandas as pd
import lightgbm as lgb

from engine.dataset import refresh
from engine.sector_data import today_pool, FEATURES, source_info, OUT, digest
from engine.reporting import csv, write_page, save_json, chart
from engine.ranking import (train, folder, checked, manifest, select, market_features,
                            calendar_features, predict, LABELS, VARIANTS, PRIMARY, load_predictions)
from engine.execution import Market, plans, simulate, COST, CASH, annual_sharpe


LIMIT = 20
POLICIES = {
    'five':'固定 5 日', 'ten':'固定 10 日', 'fifteen':'固定 15 日', 'twenty':'固定 20 日',
    'weak':'第 3 日相对弱势退出', 'trend':'强势续持', 'atr':'波动止盈', 'rank':'排名恶化退出',
    'mixed':'综合退出', 'top10':'每日前十 · 5 日',
    'recovery':'仅弱转强延至 10 日',
    'aligned':'沿用 V6 开仓计划 · 5 日'
}
FIXED = {'five':5,'ten':10,'fifteen':15,'twenty':20,'top10':5,'aligned':5}


def context(info,mkt,dates):
    """只读信号当日已知的个股和行业因子。最晚一次趋势判断在买入第 15 天。"""
    path = OUT/'datasets'/info['file']
    if digest(path)!=info['sha256']:
        raise ValueError('行情样本已变化')
    with duckdb.connect() as db:
        frame = db.execute("""select date,code,return1,sw3_return,bias_5,relative_5
                from read_parquet(?) where date>=? order by date,code""",
                [str(path),mkt.days[0]]).df()
    def grid(col):
        x = frame.pivot(index='date',columns='code',values=col)
        return x.reindex(index=pd.DatetimeIndex(dates),columns=mkt.code).to_numpy(dtype=float)
    ret = grid('return1')
    return dict(ret=ret,industry=grid('sw3_return'),market=np.nanmean(ret,axis=1),
                bias=grid('bias_5'),relative=grid('relative_5'))


def rank_panel(p,mkt):
    ranks = np.full((len(p['days']),len(mkt.code)),201,dtype=np.int16)
    for t,s in enumerate(p['scores']):
        js = [mkt.mapping[c] for c in p['codes'][t,np.argsort(-s,kind='stable')]]
        ranks[t,js] = np.arange(1,len(js)+1)
    return ranks


def exit_rule(policy,mkt,x,ranks):
    """返回 T 收盘的判断。买入当天收盘为第 1 日，退出信号最早次日开盘执行。"""
    def decide(t,pos,row):
        b,j = pos['buy_t'],pos['j']
        age = t-b+1
        if policy=='recovery':
            if age>=10:
                return '延长到期'
            if age==5:
                loss = pos['units']*pos['last'] < row['quantity']*row['buy_price']
                if not (loss and x['bias'][t,j]>0 and x['relative'][t,j]>0):
                    return '五日到期'
            return None
        staged = policy in ('mixed','trend')
        if age >= (LIMIT if staged else PRIMARY):
            return '到期'
        # 以买入价为 1 对齐除权，未扣交易费。峰值只使用已经出现的收盘价。
        value = pos['units']*pos['last']/(row['quantity']*row['buy_price'])
        pos['peak'] = max(pos.get('peak',value),value)
        if not mkt.active[t,j] or mkt.c[t,j]<=0:
            return None
        if policy in ('weak','mixed') and age==3 and value<1:
            # 只比较买入日收盘至第三日收盘的同区间收益，避免把买入前隔夜跳空算进个股。
            span = slice(b+1,t+1)
            own = np.prod(1+x['ret'][span,j])
            if own < np.prod(1+x['industry'][span,j]) and own < np.prod(1+x['market'][span]):
                return '浮亏且跑输市场和行业'
        if policy in ('rank','mixed') and 3<=age<=5:
            # 未进入初筛 200 记为 201。要求连续两个合格日转弱。
            if (np.isfinite(x['ret'][t-1:t+1,j]).all() and
                np.all(ranks[t-1:t+1,j]>100) and value<1):
                return '浮亏且连续掉出前百'
        if policy in ('atr','mixed') and age>=3 and pos['peak']>1:
            # 相对真实波幅的十日均值。已有交易日不足十天时暂不触发。
            if t>=9:
                s = slice(t-9,t+1)
                ref = mkt.p[s,j]
                if mkt.active[s,j].all() and np.all(ref>0):
                    tr = (np.maximum(mkt.high[s,j],ref)-np.minimum(mkt.low[s,j],ref))/ref
                    if 1-value/pos['peak'] >= 2*tr.mean():
                        return '从盈利峰值回落两倍波幅'
        if staged and age in (5,10,15):
            if not (value>1 and x['bias'][t,j]>0 and x['relative'][t,j]>0):
                return '未满足续持条件'
        return None
    return decide


def evaluate(info):
    a = load_predictions(info)
    mkt = Market(info,with_range=True)
    assert list(a['days'].astype('datetime64[D]').astype(str))==mkt.days[:-6]
    x = context(info,mkt,a['days'])
    # 仅在最后 20 日之前发信号。所有策略在同一个日期结束估值。
    stop = len(mkt.days)-LIMIT-1
    start = int(np.searchsorted(mkt.days,str((pd.Timestamp(info['asof'])-pd.DateOffset(years=1)
                                                +pd.Timedelta(days=1)).date())))
    cut = stop-80
    summary,segments,curves = [],[],{}
    # 让各模型使用相同的交易日期、数量和仓位，分离选股变化和 Rank IC 引起的择时变化。
    _,reference = plans(mkt,dict(a,scores=a['base']),PRIMARY,False,'adaptive',count=stop)
    for variant in VARIANTS:
        p = dict(a,scores=a[variant])
        ranks = rank_panel(p,mkt)
        days,orders = plans(mkt,p,PRIMARY,False,'adaptive',count=stop)
        detail = folder(info,'detail')/variant
        csv(detail/'signals.csv',days.iloc[start:])
        for policy in POLICIES:
            if policy=='aligned' and variant=='base':
                continue  # 该组与原版固定五日完全相同
            slots = FIXED.get(policy,PRIMARY)
            rule = None if policy in FIXED else exit_rule(policy,mkt,x,ranks)
            active = orders
            if policy in ('top10','aligned'):
                active = []
                for t,(ids,weight) in enumerate(reference):
                    size = 10 if policy=='top10' else len(ids)
                    pick = np.argsort(ranks[t],kind='stable')[:size].tolist()
                    active.append((pick,1. if policy=='top10' else weight))
            active = [([],0.)]*start+active[start:]
            stats,nav,log = simulate(mkt,active,slots,COST,exit_rule=rule)
            nav = nav.iloc[start:].reset_index(drop=True)
            done = log[log.status=='closed'].copy()
            cal = {day:t for t,day in enumerate(mkt.days)}
            held = done.sell.map(cal)-done.buy.map(cal)
            assert (done.buy.map(cal)==done.signal.map(cal)+1).all()
            assert (held-done.deferred).between(1,LIMIT).all()
            if not stats['unclosed']:
                np.testing.assert_allclose((done.paid*done.net).sum()/CASH,stats['total'],atol=1e-8)
            stats['sharpe'] = annual_sharpe(nav.nav)
            stats['payoff'] = -done.net[done.net>0].mean()/done.net[done.net<0].mean()
            stats['per_day'] = done.net.sum()/held.sum() if held.sum()>0 else np.nan
            stats.update(exposure=nav.exposure.mean(),cash_days=int((nav.positions==0).sum()),
                         hold=held.mean(),avg_win=done.net[done.net>0].mean(),
                         avg_loss=done.net[done.net<0].mean(),signals=stop-start,
                         first=mkt.days[start],last=mkt.days[stop-1],asof=mkt.days[-1])
            summary.append(dict(variant=variant,policy=policy,**stats))
            # 按原始信号日归组，仅检查稳定性。后段窗口同样是历史回放。
            for label,first,end in [('early',start,cut),('late',cut,stop)]:
                g = done[done.signal.between(mkt.days[first],mkt.days[end-1])]
                segments.append(dict(variant=variant,policy=policy,segment=label,
                    first=mkt.days[first],last=mkt.days[end-1],closed=len(g),
                    win=(g.net>0).mean(),mean=g.net.mean()))
            csv(detail/policy/'nav.csv',nav)
            csv(detail/policy/'trades.csv',log)
            curves[variant,policy] = nav.nav.to_numpy()
        print('已回放',variant,sum(row['variant']==variant for row in summary),'组',flush=True)
    result,split = pd.DataFrame(summary),pd.DataFrame(segments)
    csv(folder(info,'report')/'summary.csv',result)
    csv(folder(info,'report')/'segments.csv',split)
    return result,split,curves


def score(info,end,variant):
    """保留 V6 纯排名接口。日常评分不读取交易流水，也不推荐买卖或开仓金额。"""
    meta = manifest(info)
    def model(name):
        path = checked(info,meta,name)
        return lgb.Booster(model_str=path.read_text(encoding='utf8'))
    day,pool = today_pool(end)
    if day<info['asof']:
        raise ValueError('不能用当前训练结果倒推历史评分')
    pool = pool.sort_values('code').reset_index(drop=True)
    ok = pool.reason.eq('')
    x = pool.loc[ok,FEATURES].fillna(0).to_numpy(dtype='float32')
    raw = model('stage1.txt').predict(x,num_threads=6)
    if len(raw)<200 or not np.isfinite(raw).all():
        raise ValueError('初筛数量或预测异常')
    ids = np.argsort(-raw,kind='stable')[:200]
    z = calendar_features([day],market_features(x,ids,raw[ids])[None,:,:])
    models = {k:model(f'{variant}_{k}.txt') for k in ['enhanced','risk']}
    if any(m.feature_name()!=VARIANTS[variant] for m in models.values()):
        raise ValueError('模型特征顺序不匹配')
    values,risk = predict(models,select(z,variant)[0])
    rows = pool[['code','name','sector','reason']].copy()
    rows['day'] = day
    rows.loc[ok,'first'] = raw
    rows['rank1'] = rows['first'].rank(ascending=False,method='first').astype('Int64')
    rows.loc[np.flatnonzero(ok)[ids],'score'] = values
    rows.loc[np.flatnonzero(ok)[ids],'risk'] = risk
    rows = rows.sort_values(['score','rank1','code'],ascending=[False,True,True]).reset_index(drop=True)
    rows.loc[:199,'rank2'] = np.arange(1,201)
    dest = folder(info,'report')/'rankings'/day/variant
    csv(dest/'scores.csv',rows)
    save_json(dest/'metadata.json',dict(day=day,asof=info['asof'],variant=variant,eligible=int(ok.sum()),
              total=len(rows),features=VARIANTS[variant]))
    view = rows.head(200)[['rank2','name','code','sector','rank1','score','risk']].copy()
    view['rank2'] = view.rank2.astype(int)
    view['risk'] = view.risk.map('{:.2%}'.format)
    view.columns = ['重排','简称','代码','申万三级','初筛','综合分','风险估计']
    write_page(dest/'index.html',f'V7 · {LABELS[variant]} · 五日排名',
        f'<p>{day} 收盘 · {ok.sum():,} 只合格 · 训练截至 {info["asof"]} · 实验版</p>'
        '<p>仅展示排名，不生成交易指令。<a href="scores.csv">全部评分</a></p>'+
        view.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}'))
    print(dest/'index.html')


def report(info,result,segments,curves):
    root = folder(info,'report')
    ledger = folder(info,'detail').relative_to(root,walk_up=True).as_posix()
    split = segments.pivot(index=['variant','policy'],columns='segment',values='mean')
    data = result.set_index(['variant','policy']).join(split)
    def table(keys, label, details=False):
        rows = []
        for key in keys:
            v,p = key
            r = data.loc[key]
            row = {'方案':label(v,p),'账户净收益':f'{r.total:+.2%}','最大回撤':f'{r.dd:.2%}',
                   '逐笔胜率':f'{r.win:.2%}','单笔净收益':f'{r["mean"]:+.3%}',
                   '平均持有':f'{r.hold:.1f} 日','平均仓位':f'{r.exposure:.1%}'}
            if details:
                row.update({'后段单笔':f'{r.late:+.3%}','流水':f'<a href="{ledger}/{v}/{p}/trades.csv">{r.closed} 笔已平仓</a>'})
            rows.append(row)
        return pd.DataFrame(rows).to_html(index=False,border=0,escape=False)
    def compare(keys):
        colors = ['#174c72','#03816f','#b36a16','#8043bf']
        return chart([(LABELS[v],color,curves[v,p]) for (v,p),color in zip(keys,colors)])
    main = [(v,'five') for v in LABELS]
    aligned = [(v,'aligned' if v!='base' else 'five') for v in LABELS]
    first = result.iloc[0]
    late = segments[segments.segment=='late'].iloc[0]
    best = data.total.idxmax()
    winner = data.loc[best]
    better = ((data.total>first.total) & (data.win>first.win)).sum()
    # 用户优先看胜率，同时要求单笔均值和账户收益提高。保留所有实验供交叉检查。
    eligible = data[(data.total>first.total)&(data.win>first.win)&(data['mean']>first['mean'])]
    focus = '<p>未发现同时提高胜率、单笔均值和账户收益的方案。</p>'
    if not eligible.empty:
        key = eligible.win.idxmax()
        v,p = key
        def trades(policy):
            return pd.read_csv(folder(info,'detail')/v/policy/'trades.csv').query("status=='closed'")
        before,after = trades('five'),trades(p)
        focus = '<h2>优先看胜率</h2>'+table([('base','five'),key],
                    lambda variant,policy: LABELS[variant]+' · '+POLICIES[policy],True)
        focus += (f'<p>在同时改善胜率、单笔均值和账户收益的 {len(eligible)} 组中，上表第二行胜率最高。'
                  f'与同一排名的固定五日相比，亏损交易平均收益由 {before.net[before.net<0].mean():.2%} '
                  f'变为 {after.net[after.net<0].mean():.2%}，净亏至少 5% 的笔数由 {(before.net<=-.05).sum()} '
                  f'变为 {(after.net<=-.05).sum()}。</p>')
        if p=='recovery':
            extended = after[after.exit_reason=='延长到期']
            focus += (f'<p>延长至第十日的 {len(extended)} 笔来自 {extended.signal.nunique()} 个信号日。'
                      '该规则是在首轮对照后加入的，仍需用未参与选型的新行情验证。</p>')
    by_variant = lambda v,p: LABELS[v]
    by_policy = lambda v,p: POLICIES[p]
    blocks = ''.join(f'<details><summary>{LABELS[v]} · 各退出规则及流水</summary>'+
                     table([(v,p) for p in POLICIES if (v,p) in data.index],by_policy,True)+'</details>'
                     for v in LABELS)
    write_page(root/'index.html','V7 · 大盘情绪、自然季度与持仓期限',f"""
    <style>summary{{cursor:pointer;color:#087067;font-weight:bold;padding:12px 0}}
    details{{border-bottom:1px solid #cfdede}}svg{{margin-top:12px}}</style>
    <p>沪深合格股 · {first['first']} 至 {first['last']} 共 {first.signals} 个信号日 · 估值截至 {first['asof']}</p>
    <aside><b>与原版五日基准相比，{better} 组同时提高了账户收益和逐笔胜率。</b><br>
    账户收益最高的是「{LABELS[best[0]]} · {POLICIES[best[1]]}」，累计 {winner.total:+.2%}，
    逐笔胜率 {winner.win:.2%}，前段与后段单笔平均净收益分别为 {winner.early:+.3%}、{winner.late:+.3%}。</aside>
    <p>四组共用历史初筛的 200 只候选，每 20 日滚动重训。历史行情已用于选型，分段表现只作稳定性检查。</p>
    {focus}
    <h2>01　同一开仓规则，持有五日</h2>
    <p>大盘情绪和季度均在原有 53 项特征上增加。每组按各自已兑现的排序质量确定当天新仓数量。</p>
    {table(main,by_variant)}<h3>账户净值 · 起始为 1</h3>{compare(main)}
    <p>横轴按交易日排列，从 {first['first']} 至 {first['asof']}。最后 20 个交易日留给退出，不再新发信号。</p>
    <h2>02　沿用 V6 的开仓计划</h2>
    <p>统一开仓日期、计划数量与批次比例，只替换排序。实际成交仍受价格、整手和拒单影响。</p>
    {table(aligned,by_variant)}
    <h2>03　每天固定前十，持有五日</h2>
    <p>关闭市场与排序质量过滤，直接检验榜单前十的模拟表现。</p>
    {table([(v,'top10') for v in LABELS],by_variant)}
    <h2>04　改变卖出时间</h2>
    <p>原版排名下的对照。固定周期按对应天数分批，动态退出沿用五份资金，续持时仅分配剩余资金。</p>
    {table([(v,p) for v,p in data.index if v=='base' and p!='top10'],by_policy)}
    <details><summary>如何判断提前退出和继续持有</summary>
    <p>第 3 日浮亏且买入日收盘以来同时跑输合格池和申万三级行业，触发弱势退出。第 3 至 5 日浮亏且连续两个合格日排名在 100 名之后，触发排名退出。</p>
    <p>第 5、10、15 日收盘浮盈、站上五日均线且近五日跑赢所属行业，才继续持有，最迟第 20 日发出退出信号。
    波动止盈从第 3 日起检查，曾经浮盈且从最高收盘价回落至少两倍十日平均相对真实波幅时触发。综合退出合并以上规则。</p>
    <p>另测弱转强方案。第 5 日浮亏、站上五日线且近五日跑赢行业时延长到第 10 日，其余第 5 日到期。这项规则在首轮分析后追加，需要新行情验证。</p></details>
    <h2>05　全部 {len(result)} 组</h2>
    <p>后段为信号日 {late['first']} 至 {late['last']} 的已平仓交易，显示单笔平均净收益。
    点击笔数查看流水。<a href="summary.csv">账户统计</a>　<a href="segments.csv">前后段对比</a></p>
    {blocks}
    <h2>统计口径</h2>
    <p>起始 500 万元，收盘后判断，下一交易日开盘执行。买卖各收 0.05%，未计额外滑点。
    未成交买单取消，卖出受阻则顺延。未平仓计入净值，胜率只统计已平仓且净收益严格为正的比例。
    三年样本只覆盖少数年度循环。不同组合共享样本，最高历史收益不等于未来期望收益。</p>""")
    print(root/'index.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','compare','score','all'])
    parser.add_argument('--variant',choices=list(VARIANTS),default='both',help='仅指定评分使用的实验模型')
    parser.add_argument('--refresh',action='store_true')
    args = parser.parse_args()
    if args.refresh and args.mode!='score':
        parser.error('--refresh 仅用于 score')
    info = source_info()
    if args.mode in ('train','all'):
        train(info)
    if args.mode in ('compare','all'):
        report(info,*evaluate(info))
    if args.mode in ('score','all'):
        day = date.today() if args.mode=='score' else date.fromisoformat(info['asof'])
        score(info,refresh(day,21) if args.refresh else day,args.variant)


if __name__=='__main__':
    main()
