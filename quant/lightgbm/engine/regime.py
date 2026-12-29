"""市场分类、分批止盈及共享账户回测。"""
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from engine import dataset
from engine.reporting import csv
from engine.sector_data import SRC, prepare_history
from engine.execution import Market, plans, simulate, COST, CASH, annual_sharpe, summarize
from engine.paths import MAX_AGE, PROFIT, FLOOR, verify, when
from engine.ranking import folder, load_predictions


# 固定原有排名与分批规则。每个开关都保留独立对照，避免把跳过某只股票当成止盈效果。
CASES = {
    'base': ('V7.1 原规则', set()),
    'mood': ('仅环境减仓', {'mood'}),
    'trail': ('仅强股续持', {'trail'}),
    'cut': ('仅缩短亏损持有', {'cut'}),
    'pair': ('环境＋续持', {'mood', 'trail'}),
    'joint': ('环境＋续持＋控亏', {'mood', 'trail', 'cut'}),
    'guard': ('仅排除一字跌停', {'guard'}),
    'all': ('三项＋一字过滤', {'mood', 'trail', 'cut', 'guard'}),
    # 第二轮探索。在相同开仓规则下，对比正常落袋、普遍续持和保留已有较厚浮盈的交易。
    'protect': ('环境＋一字过滤', {'mood', 'guard'}),
    'run': ('防护＋强股续持', {'mood', 'guard', 'trail'}),
    'cushion': ('防护＋浮盈达 3% 续持', {'mood', 'guard', 'trail', 'cushion'}),
    'selective': ('环境＋浮盈达 3% 续持', {'mood', 'trail', 'cushion'}),
    'third': ('防护＋留三分之一', {'mood', 'guard', 'trail', 'third'}),
    'half': ('防护＋留一半', {'mood', 'guard', 'trail', 'half'}),
    'reserve': ('防护＋厚浮盈留一半', {'mood', 'guard', 'trail', 'half', 'cushion'}),
    'split_only': ('仅留三分之一', {'trail', 'third'}),
    # 探索市场状态能否帮助决定何时延长持有。判断时点是首次达到止盈线的收盘。
    'confirm': ('防护＋顺势留三分之一', {'mood', 'guard', 'trail', 'third', 'confirm'}),
    'confirm_half': ('防护＋顺势留一半', {'mood', 'guard', 'trail', 'half', 'confirm'}),
    'ungated': ('环境＋顺势留三分之一', {'mood', 'trail', 'third', 'confirm'}),
}
BREAK = '强股瓦解'
FALL = '普跌'
TREND = '结构强势'
WIDE = '普涨'
WEAK = '弱势'
MIXED = '震荡分化'


def classify(up, ma20, tail, mean, leader, concentrated):
    """先看昨日强股是否同步走弱。结构强势只描述量价集中，无法识别持有人。"""
    if concentrated and up < .4 and leader <= -.02 and leader - mean <= -.01:
        return BREAK
    if up < .25 or tail >= .1:
        return FALL
    if ma20 >= .55 and up >= .6:
        return WIDE
    if concentrated and leader > 0 and leader > mean and ma20 < .55:
        return TREND
    return WEAK if ma20 < .35 else MIXED


def environment(info, count):
    """预热 21 日。先用 T-1 的动量、成交额圈定强股，再看该组在 T 的表现。"""
    # 与训练时相同，历史包提供预热期，近期日线来自已提交的整日快照。
    with duckdb.connect(str(dataset.DB), read_only=True) as db:
        prepare_history(db, SRC, date.fromisoformat(info['warmup_from']), date.fromisoformat(info['asof']))
        bars = db.execute("""from prices where date in (select day from calendar order by day desc limit ?)
                             order by date,code""", [count + 21]).df()
    return classify_bars(bars)


def classify_bars(bars):
    """历史回测与逐日验证共享分类公式。首个有效环境需要 22 个交易日。"""
    features, eligible, *_ = dataset.factors(bars)
    def panel(name):
        return features[dataset.NAMES.index(name)].where(eligible).iloc[20:]
    move, mom, amount, bias = map(panel, ('return1', 'momentum_20', 'log_amount', 'bias_20'))
    amount = np.expm1(amount)
    leaders = mom.rank(axis=1, pct=True) > .9
    share = amount.where(leaders).sum(axis=1) / amount.sum(axis=1)
    strength = mom.where(leaders).mean(axis=1)
    output = pd.DataFrame(dict(
        up=move.gt(0).sum(axis=1) / move.count(axis=1),
        ma20=bias.gt(0).sum(axis=1) / bias.count(axis=1),
        tail=move.le(-.05).sum(axis=1) / move.count(axis=1),
        market=move.mean(axis=1),
        leader=move.where(leaders.shift(1, fill_value=False)).mean(axis=1),
        prior_share=share.shift(), prior_momentum=strength.shift(),
        prior_gap=(strength - mom.median(axis=1)).shift(),
    )).iloc[1:].copy()
    if not np.isfinite(output.to_numpy()).all():
        raise ValueError('市场或强股截面缺失，请检查行情覆盖')
    output['state'] = [classify(r.up, r.ma20, r.tail, r.market, r.leader,
                                r.prior_share >= .18 and r.prior_momentum >= .10 and r.prior_gap >= .10)
                       for r in output.itertuples()]
    output.insert(0, 'day', output.index.strftime('%Y-%m-%d'))
    return output.reset_index(drop=True)


def exit_policy(m, states, flags):
    """首次收盘发单后不再撤单。浮盈按除权衔接计算，盘中最高价不视为可成交价。"""
    if not flags.intersection({'trail', 'cut'}):
        return when((PROFIT, FLOOR, MAX_AGE))

    def decide(t, pos, row):
        j = pos['j']
        age = t - pos['buy_t'] + 1
        gain = round(float(pos['units'] * pos['last'] / (row['quantity'] * row['buy_price']) - 1), 10)
        peak = pos['peak'] = max(gain, pos.get('peak', 0.))
        if gain <= (-.04 if 'cut' in flags else FLOOR):
            return '止损'
        if age >= MAX_AGE:
            return '到期'
        if 'cut' in flags and age >= 10 and gain <= 0:
            return '十日未转正'
        if peak < PROFIT:
            return None
        if 'trail' not in flags or (flags.intersection({'half', 'third'}) and pos['leg'] == 0):
            return '止盈'
        if states[t] in (FALL, BREAK):
            return '市场转弱退出'
        # 达标当天只让收盘在上三分之一、且当日上涨的股票续持。后续按收盘峰值回吐退出。
        if not pos.get('running'):
            if 'confirm' in flags and states[t] not in (WIDE, TREND):
                return '未获市场确认'
            if 'cushion' in flags and gain < .03:
                return '止盈'
            high, low, close = m.high[t, j], m.low[t, j], m.c[t, j]
            if not (close > m.p[t, j] and close >= low + (high - low) * 2 / 3):
                return '止盈'
            pos['running'] = True
        if peak - gain >= max(.01, peak / 3):
            return '盈利回吐'
        return None
    return decide


def split_rule(flags):
    """第二份才可延后退出。整批向下取整，股数太少的买单全部按原止盈线退出。"""
    if not flags.intersection({'half', 'third'}):
        return None
    def parts(lots):
        keep = lots // (2 if 'half' in flags else 3)
        return [lots - keep, keep] if keep else [lots]
    return parts


def combine(log):
    """一笔买入只算一次。按成本加权，任意一部分未卖完就不参与胜率统计。"""
    keys = ['signal', 'code']
    trades = log.loc[log.buy.notna()].copy()
    trades['proceeds'] = trades.paid * (1 + trades.net)
    trades['price_x_shares'] = trades.sell_price * trades.quantity
    trades['open'] = trades.status.eq('open')
    trades['sell'] = trades.sell.fillna('')
    trades['exit_reason'] = trades.exit_reason.fillna('')
    grouped = trades.groupby(keys, sort=False, as_index=False).agg(
        quantity=('quantity', 'sum'), deferred=('deferred', 'max'), buy=('buy', 'first'),
        buy_price=('buy_price', 'first'), paid=('paid', 'sum'), sell=('sell', 'max'),
        proceeds=('proceeds', 'sum'), prices=('price_x_shares', 'sum'), unclosed=('open', 'any'),
        exit_reason=('exit_reason', lambda s: ' / '.join(dict.fromkeys(s))))
    grouped['status'] = np.where(grouped.unclosed, 'open', 'closed')
    grouped['net'] = grouped.proceeds / grouped.paid - 1
    grouped['sell_price'] = grouped.prices / grouped.quantity
    grouped.loc[grouped.unclosed, ['sell','sell_price','net']] = np.nan
    return pd.concat([grouped[log.columns], log.loc[log.buy.isna()]], ignore_index=True).sort_values('signal', kind='stable')


def make_orders(m, original, states, flags):
    """市场减仓只对新增批次有效。一字跌停依据 T 日全日成交区间，空出的金额留现金。"""
    orders = []
    for t, (selected, weight) in enumerate(original):
        if 'mood' in flags:
            if states[t] == BREAK:
                weight = 0.
            elif states[t] == FALL:
                weight *= .5
        if 'guard' in flags and selected:
            kept = [j for j in selected if not (m.high[t, j] == m.low[t, j] and
                                                 m.reject(t, j, False) == 'limit_down')]
            weight *= len(kept) / len(selected)
            selected = kept
        orders.append((selected if weight else [], weight))
    return orders


def prepare(info):
    with np.load(verify(info) / 'rolling.npz') as raw:
        a = load_predictions(info)
        for k in ('days', 'codes'):
            np.testing.assert_array_equal(raw[k], a[k])
        scores = raw['win']
    m = Market(info, with_range=True)
    env = environment(info, len(m.days))
    np.testing.assert_array_equal(m.days, env.day)
    start = int(np.searchsorted(m.days, str((pd.Timestamp(info['asof']) - pd.DateOffset(years=1)
                                            + pd.Timedelta(days=1)).date())))
    stop = len(m.days) - MAX_AGE - 1
    _, ref = plans(m, dict(a, scores=a['base']), 5, False, 'adaptive', count=stop)
    orders = []
    for t, (orig, weight) in enumerate(ref):
        ids = np.argsort(-scores[t], kind='stable')[:len(orig)]
        orders.append(([m.mapping[c] for c in a['codes'][t, ids]], weight))
    env['signal_window'] = env.index.to_series().between(start, stop - 1)
    env['planned'] = [len(v) for v, w in orders] + [0] * (len(m.days) - stop)
    return m, env, orders, start, stop


def trade_stats(net):
    gain, loss = net[net > 0].mean(), net[net < 0].mean()
    return dict(closed=len(net), win=(net > 0).mean(), mean=net.mean(), mean_gain=gain,
                mean_loss=loss, payoff=-gain / loss if loss < 0 else np.nan)


def evaluate(info):
    return replay_cases(info, prepare(info), CASES, 'regime',
                        lambda key, m, states, flags: exit_policy(m, states, flags))


def replay_cases(info, prepared, cases, directory, policy, *, order_sets=None):
    """跨版本共用撮合、分批核算和时间边界。可传同日同预算的不同排序。"""
    m, env, original, start, stop = prepared
    states = env.state.tolist()
    cal = {d: i for i, d in enumerate(m.days)}
    cut = stop - 80
    sections = [('full', start, stop, len(m.days), COST), ('stress', start, stop, len(m.days), .003),
                ('early', start, cut - MAX_AGE - 1, cut, COST), ('late', cut, stop, len(m.days), COST)]
    root = folder(info, 'report') / directory
    detail = folder(info, 'detail') / directory
    results, regimes = [], []
    curves = {}
    for key, (_, flags) in cases.items():
        selected = original if order_sets is None else order_sets[key]
        orders = make_orders(m, selected, states, flags)
        for period, left, right, end, fee in sections:
            plan = [([], 0.)] * left + orders[left:right]
            split = split_rule(flags)
            _, nav, log = simulate(m, plan, 5, fee, exit_rule=policy(key, m, states, flags), split_lots=split)
            nav = nav.iloc[left:end]
            # 未在本段最后一个交易日内成交的卖出只能计入浮动市值。
            later = log.sell.notna() & (log.sell > m.days[end - 1])
            log.loc[later, 'status'] = 'open'
            log.loc[later, 'net'] = np.nan
            if split:
                if period == 'full':
                    csv(detail / key / 'legs.csv', log)
                log = combine(log)
            done = log.loc[log.status == 'closed']
            summary = summarize(log, nav, m.days[left:right])
            summary['sharpe'] = annual_sharpe(nav.nav)
            summary.update(trade_stats(done.net))
            assert (done.buy.map(cal) == done.signal.map(cal) + 1).all()
            assert (done.sell.map(cal) - done.buy.map(cal) - done.deferred).between(1, MAX_AGE).all()
            if not summary['open']:
                np.testing.assert_allclose(summary['total'], (done.paid * done.net).sum() / CASH, atol=1e-8)
            results.append(dict(key=key, period=period, first=m.days[left], last=m.days[right - 1],
                                asof=m.days[end - 1], cost=fee, **summary))
            if period != 'full':
                continue
            log['state'] = log.signal.map(env.set_index('day').state)
            curves[key] = nav.nav.to_numpy()
            csv(detail / key / 'trades.csv', log)
            csv(detail / key / 'nav.csv', nav)
            for state, days in env.iloc[start:stop].groupby('state'):
                g = done.loc[done.signal.isin(days.day)]
                regimes.append(dict(key=key, state=state, sessions=len(days), traded=g.signal.nunique(),
                                    contribution=(g.paid * g.net).sum() / CASH, **trade_stats(g.net)))
    result = pd.DataFrame(results)
    groups = pd.DataFrame(regimes)
    ref = folder(info, 'report') / 'win' / 'summary.csv'
    if directory == 'regime' and ref.exists():
        prev = pd.read_csv(ref).query("key == 'path'").set_index('period')
        check = result.query("key == 'base'").set_index('period')
        cols = ['closed', 'win', 'mean', 'total', 'dd', 'open']
        np.testing.assert_allclose(check[cols], prev.loc[check.index, cols], atol=1e-8)
    csv(root / 'summary.csv', result)
    csv(root / 'regimes.csv', groups)
    csv(root / 'daily.csv', env.iloc[start:])
    print(result[['key','period','closed','win','payoff','mean','total','dd','sharpe']].round(5).to_string(index=False))
    return result, groups, curves, env.iloc[start:]
