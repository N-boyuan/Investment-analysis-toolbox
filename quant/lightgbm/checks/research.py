"""核对滚动窗口、训练标签、仓位、账户、成交时点和报告链接。"""
import re
from types import SimpleNamespace
import numpy as np
import pandas as pd

from engine.ranking import folder, calendar_features, VARIANTS, manifest, checked, load_predictions
from engine.sector_data import source_info
from research.ranking import POLICIES
from engine.execution import annual_sharpe, simulate, COST


def synthetic():
    # 一天上涨、一天空仓不变。去掉零收益日会使夏普失真。
    np.testing.assert_allclose(annual_sharpe(pd.Series([1.,1.01,1.01])),np.sqrt(125))
    for values in ([1.,1.01],[1.,1.,1.],[1.,np.nan,1.02,1.03]):
        assert np.isnan(annual_sharpe(pd.Series(values)))
    from engine.paths import reason
    assert reason(1,.01-1e-14)=='止盈' and reason(1,-.05+1e-14)=='止损'
    assert reason(19,0) is None and reason(20,0)=='到期'
    q = calendar_features(['2025-12-31','2026-01-01','2026-04-01','2026-07-01','2026-10-01'],
                          np.zeros((5,1,1),dtype='float32'))
    np.testing.assert_array_equal(q[:,0,1:],np.eye(4)[[3,0,1,2,3]])
    # 续持时不能重复使用已占用资金。卖出被拒后不再重新判断，次日直接重试。
    price = np.full((8,1),10.)
    m = SimpleNamespace(days=list('abcdefgh'),code=['sz.000001'],active=price>0,
                        p=price,o=price,c=price,reject=lambda t,j,buy:'stop' if t==5 else '')
    def exit4(t,pos,row):
        assert t<=4
        return 'exit' if t==4 else None
    _,nav,log = simulate(m,[([0],1.),([0],1.)],1,COST,exit_rule=exit4)
    assert log.buy.count()==1 and log.sell.iloc[0]=='g' and log.deferred.iloc[0]==1
    assert nav.exposure.max()<=1

    from engine.regime import (CASES, classify, split_rule, exit_policy, combine,
                           WIDE, BREAK, FALL, TREND, MIXED)
    assert classify(.2,.45,.09,-.012,-.03,True)==BREAK
    assert classify(.2,.45,.09,-.012,-.03,False)==FALL
    assert classify(.48,.45,.01,.002,.01,True)==TREND
    flags = CASES['confirm'][1]
    split = split_rule(flags)
    assert split(2)==[2] and split(7)==[5,2]
    # 1000 元一批，分三批买入。两批止盈，剩余一批回吐后遇到受阻，下一天再退出。
    def px(values):
        return np.array(values,dtype=float).reshape(-1,1)
    m = SimpleNamespace(days=list('abcdef'),code=['sz.000001'],active=np.ones((6,1),bool),
        p=px([10,10,10.2,10.6,10.3,10.2]),o=px([10,10,10.2,10.6,10.3,10.1]),
        c=px([10,10.2,10.6,10.3,10.2,10.1]),high=px([10,10.2,10.6,10.5,10.4,10.2]),
        low=px([10,10,10.1,10.1,10.2,10]),reject=lambda t,j,buy:'stop' if t==4 else None)
    from engine.execution import CASH
    def replay(state):
        return simulate(m,[([0],3100/CASH)],1,0.,exit_rule=exit_policy(m,[state]*6,flags),split_lots=split)
    _,nav,legs = replay(WIDE)
    assert list(legs.sell)==['c','f'] and list(legs.deferred)==[0,1]
    t = combine(legs)
    assert len(t)==1 and t.quantity.iloc[0]==300 and t.sell.iloc[0]=='f'
    np.testing.assert_allclose(t.net.iloc[0],50/3000)
    np.testing.assert_allclose(nav.nav.iloc[-1],1+50/CASH)
    assert list(replay(MIXED)[2].sell)==['c','c']
    legs.loc[1,'status']='open'
    assert combine(legs).net.isna().all()
    from engine.holding import sale_grid, targets
    from engine.holding import decision, WHOLE
    # T+1 跌停，今天和明天发单都在 T+2 成交，多持一天增量为零。末尾无成交不可当成零收益。
    blocked = SimpleNamespace(days=list('abcdef'),active=np.ones((6,1),bool),
        p=px([10]*6),o=px([10,9,10,9.5,10,9]),reject=lambda t,j,buy:t in (1,5))
    grid = sale_grid(blocked)
    keep, end, extra, risk = targets(blocked.o,grid,np.array([0,1]),np.array([0,0]))
    assert keep.tolist()==[True,False] and end.tolist()==[4]
    assert extra.tolist()==[0.] and risk.tolist()==[1.]
    # 五日目标比较 T+6 与 T+1 卖价。T+5 的大跌不应算进三日风险。
    prices = px([10,10,10,10,10,8,11])
    keep,end,extra,risk = targets(prices,np.arange(7)[:,None],np.array([0]),np.array([0]),horizon=5)
    assert keep.all() and end.tolist()==[6] and risk.tolist()==[0.]
    np.testing.assert_allclose(extra,[.10])
    # 19 日前后切换模型。复评间隔内忽略五日收益波动，风险仍能逐日触发。
    flat = SimpleNamespace(code=['sz.000001'],active=np.ones((62,1),bool),
                           p=px([10]*62),o=px([10]*62),c=px([10]*62))
    def early(t,s,c):
        assert 1<=t-s<20
        return .01,.01
    def late(t,s,c):
        assert 20<=t-s<30
        return (.01 if t==20 else -.01),(.15 if t==22 else .01)
    weekly = decision('daily',flat,None,WHOLE,early,max_age=30,weekly_forecast=late)
    row = dict(quantity=1,buy_price=10.)
    position = dict(buy_t=1,j=0,units=1.,last=10.)
    assert all(weekly(t,position,row) is None for t in range(1,22))
    assert weekly(22,position.copy(),row)=='三日风险偏高'
    assert weekly(25,position.copy(),row)=='五日续持收益非正'
    assert weekly(30,position.copy(),row)=='到期'
    assert weekly(21,dict(position,last=9.5),row)=='止损'
    # 短线持仓上限约束训练与交易，不改变观察历史的长度。
    from engine.holding import model_dir
    for call in (lambda: model_dir({},31),lambda: decision('daily',flat,None,WHOLE,early,max_age=31)):
        try:
            call()
        except ValueError as exc:
            assert '30' in str(exc)
        else:
            raise AssertionError('不应允许超过 30 个交易日')
    # 买入日收盘查当日预测，下一交易日才能卖出。
    calls = []
    def forecast(t,s,code):
        calls.append((t,s))
        return .01,.15
    rule = decision('daily',m,[WIDE]*6,WHOLE,forecast)
    _,_,sold = simulate(m,[([0],3100/CASH)],1,0.,exit_rule=rule)
    assert calls==[(1,0)] and sold.sell.iloc[0]=='c'
    from engine.risk import single_trade, metrics
    # 卖出开盘后的日内低点不属于这笔持仓。若卖出延迟，受阻当天仍在风险区间内。
    m.low = px([10,9.6,8.,9.,10.,10.])
    rule = lambda t,pos,row: t==1
    ret,low,end = single_trade(m,rule,0,0)
    np.testing.assert_allclose([ret,low,end],[1.02*(1-COST/2)/(1+COST/2)-1,-.04,2])
    m.reject = lambda t,j,buy: t==2
    _,low,end = single_trade(m,rule,0,0)
    np.testing.assert_allclose([low,end],[-.20,3])
    m.reject = lambda t,j,buy: buy
    ret,low,end = single_trade(m,rule,0,0)
    assert np.isnan(ret) and np.isnan(low) and end==-1
    # 其余条件相同时，较少触及浮亏阈值的标的应排在前面。
    f = metrics(dict(win=np.array([.75,.75]),gain=np.array([.04,.04]),
                     loss=np.array([-.08,-.08]),underwater=np.array([.12,.22])))
    np.testing.assert_allclose(f['net'],.01)
    np.testing.assert_allclose(f['payoff'],.5)
    assert f['score'][0]>f['score'][1]


def verify_risk(info,root):
    """逐笔成交和净值独立复算三版的动态数量与前十上限结果。"""
    from engine.risk import checked as risk_folder, HEADS, metrics
    from research.risk import CASES
    with np.load(risk_folder(info)/'rolling.npz') as raw:
        for field,value in metrics({key:raw[key] for key in HEADS}).items():
            np.testing.assert_allclose(value,raw[field])
    summary = pd.read_csv(root/'summary.csv')
    assert set(summary.key)==set(CASES) and set(summary.period)=={'full','early','late','stress'}
    assert len(summary)==4*len(CASES) and not summary.duplicated(['key','period']).any()
    top = pd.read_csv(root/'top10.csv')
    assert not top.duplicated(['version','signal','codes']).any()
    assert top.groupby(['version','signal']).size().eq(10).all()
    for r in summary[summary.period=='full'].itertuples():
        detail = folder(info,'detail')/'risk'/r.key
        tr = pd.read_csv(detail/'trades.csv').query("status=='closed'")
        net = tr.net
        assert len(net)==r.closed and net.gt(0).sum()==r.wins
        assert not tr.duplicated(['signal','code']).any()
        nav = pd.read_csv(detail/'nav.csv')
        assert nav.day.iloc[0]==r.first and nav.day.iloc[-1]==r.asof
        assert nav.exposure.between(-1e-8,1+1e-8).all() and tr.signal.le(r.last).all()
        levels = nav.nav.to_numpy()
        ret = np.diff(levels)/levels[:-1]
        np.testing.assert_allclose([net.gt(0).mean(),-net[net>0].mean()/net[net<0].mean(),
                                    levels[-1]-1,(levels/np.maximum.accumulate(levels)-1).min(),
                                    ret.mean()*np.sqrt(250)/ret.std(ddof=1)],
                                   [r.win,r.payoff,r.total,r.dd,r.sharpe],atol=1e-6)
        if r.key.endswith('_10'):
            assert tr.groupby('signal').size().le(10).all()
            if r.key in ('v73_10','v74_10'):
                g = top[top.traded & (top.version==r.key[:-3])]
                assert len(g)==len(tr)
                joined = tr.merge(g,left_on=['signal','code'],right_on=['signal','codes'],
                                  how='left',validate='one_to_one',suffixes=('','_pred'))
                np.testing.assert_allclose(joined.realized,joined.net,atol=1e-8)
    print('PASS V7.4 rolling predictions, 6 portfolios, 5 metrics and TOP10 attribution')


def verify():
    info = source_info()
    root = folder(info,'report')
    meta = manifest(info)
    for name in meta['hashes']:
        checked(info,meta,name)
    a = load_predictions(info)
    for v in VARIANTS:
        assert np.isfinite(a[v]).all() and a[v].shape==a['codes'].shape
    summary = pd.read_csv(root/'summary.csv')
    assert len(summary)==len(POLICIES)*len(VARIANTS)-1
    assert not summary.duplicated(['policy','variant']).any()
    for r in summary.itertuples():
        detail = folder(info,'detail')/r.variant/r.policy
        nav = pd.read_csv(detail/'nav.csv')
        log = pd.read_csv(detail/'trades.csv')
        done = log[log.status=='closed']
        assert r.closed==len(done) and r.unclosed==(log.status=='open').sum()
        assert nav.exposure.between(-1e-8,1+1e-8).all()
        np.testing.assert_allclose([nav.nav.iloc[-1]-1,(done.net>0).mean(),done.net.mean()],
                                   [r.total,r.win,r.mean],atol=1e-7)
        if r.policy=='recovery':
            cal = dict(zip(nav.day,nav.index))
            holds = done.sell.map(cal)-done.buy.map(cal)-done.deferred
            assert holds.isin([5,10]).all()
    if (root/'win'/'summary.csv').exists():
        from engine.paths import verify as verify_path
        from research.paths import RULES,EXPERIMENTS,EXTRA
        verify_path(info)
        result = pd.read_csv(root/'win'/'summary.csv')
        assert set(result.key)==set(RULES)|set(EXPERIMENTS)|set(EXTRA)
        assert set(result.period)=={'full','early','late','stress'}
        assert (result.groupby(['key','period']).size()==1).all()
        for r in result[result.period=='full'].itertuples():
            detail = folder(info,'detail')/'win'/r.key
            tr = pd.read_csv(detail/'trades.csv')
            nav = pd.read_csv(detail/'nav.csv')
            net = tr.loc[tr.status=='closed','net']
            assert len(net)==r.closed and (net>0).sum()==r.wins
            assert nav.exposure.between(-1e-8,1+1e-8).all()
            np.testing.assert_allclose([net.mean(),(net>0).mean(),nav.nav.iloc[-1]-1],
                                       [r.mean,r.win,r.total],atol=1e-7)
            if r.key in ('five','recovery'):
                ref=summary[(summary.variant=='base')&(summary.policy==r.key)].iloc[0]
                np.testing.assert_allclose([r.total,r.win],[ref.total,ref.win],atol=1e-7)
        print('PASS path experiments',len(result),'period and cost comparisons')
    if (root/'regime'/'summary.csv').exists():
        from engine.regime import CASES, split_rule, combine
        from engine.execution import CASH
        result = pd.read_csv(root/'regime'/'summary.csv')
        daily = pd.read_csv(root/'regime'/'daily.csv')
        assert len(result)==4*len(CASES) and not result.duplicated(['key','period']).any()
        assert not daily.signal_window.tail(21).any()
        for r in result[result.period=='full'].itertuples():
            detail = folder(info,'detail')/'regime'/r.key
            tr = pd.read_csv(detail/'trades.csv')
            nav = pd.read_csv(detail/'nav.csv')
            assert nav.day.tolist()==daily.day.tolist() and nav.exposure.between(-1e-8,1+1e-8).all()
            # 从导出的净值独立复算，允许 CSV 写出时保留九位有效数字的舍入误差。
            levels = nav.nav.to_numpy()
            daily_ret = np.diff(levels)/levels[:-1]
            vol = np.std(daily_ret,ddof=1)
            expected = daily_ret.mean()*np.sqrt(250)/vol if vol>0 else np.nan
            np.testing.assert_allclose(r.sharpe,expected,atol=1e-5,equal_nan=True)
            assert not tr.duplicated(['signal','code']).any()
            if split_rule(CASES[r.key][1]):
                raw = pd.read_csv(detail/'legs.csv')
                agg = combine(raw)
                np.testing.assert_allclose(agg.net,tr.net,atol=1e-7,equal_nan=True)
                assert raw.quantity.sum()==tr.quantity.sum()
            done = tr[tr.status=='closed']
            assert len(done)==r.closed and (done.net>0).sum()==r.wins
            assert (done.state==done.signal.map(daily.set_index('day').state)).all()
            if r.open==0:
                np.testing.assert_allclose((done.net*done.paid).sum()/CASH,r.total,atol=1e-7)
            np.testing.assert_allclose(nav.nav.iloc[-1]-1,r.total,atol=1e-7)
        print('PASS regime experiments',len(result),'period and cost comparisons')
    if (root/'hold'/'summary.csv').exists():
        from engine.holding import predictions
        from research.holding import EXPERIMENTS
        from engine.execution import CASH
        p,meta = predictions(info)
        np.testing.assert_array_equal(p['codes'],a['codes'])
        np.testing.assert_array_equal(p['days'][:-6],a['days'].astype('datetime64[D]').astype(str))
        assert all(w['train_exit']<w['first'] for w in meta['windows'])
        assert np.array_equal(np.isfinite(p['extra']),np.isfinite(p['risk']))
        assert 0<=np.nanmin(p['risk'])<=np.nanmax(p['risk'])<=1
        result = pd.read_csv(root/'hold'/'summary.csv')
        assert len(result)==4*len(EXPERIMENTS) and not result.duplicated(['key','period']).any()
        for r in result[result.period=='full'].itertuples():
            detail = folder(info,'detail')/'hold'/r.key
            nav = pd.read_csv(detail/'nav.csv')
            tr = pd.read_csv(detail/'trades.csv').query("status=='closed'")
            assert len(tr)==r.closed and not tr.duplicated(['signal','code']).any()
            assert nav.exposure.between(-1e-8,1+1e-8).all()
            cal = dict(zip(nav.day,nav.index))
            assert (tr.buy.map(cal)==tr.signal.map(cal)+1).all()
            assert (tr.sell.map(cal)-tr.buy.map(cal)-tr.deferred).between(1,20).all()
            if r.open==0:
                np.testing.assert_allclose((tr.net*tr.paid).sum()/CASH,r.total,atol=1e-7)
            np.testing.assert_allclose([nav.nav.iloc[-1]-1,annual_sharpe(nav.nav),(tr.net>0).mean()],
                                       [r.total,r.sharpe,r.win],atol=1e-5)
        print('PASS hold experiments',len(result),'period and cost comparisons')
    if (root/'risk'/'summary.csv').exists():
        verify_risk(info,root/'risk')
    for page in root.rglob('*.html'):
        html = page.read_text(encoding='utf8')
        assert 'bound method' not in html and 'nan%' not in html.lower()
        for link in re.findall('href="([^"]+)"',html):
            assert (page.parent/link).is_file(),link
    print('PASS',len(summary),'scenarios, calendar, labels, cash, timing, links')


if __name__=='__main__':
    synthetic()
    verify()
