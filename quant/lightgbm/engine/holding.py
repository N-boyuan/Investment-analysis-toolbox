"""逐日持仓模型、增量收益和风险预测、卖出决策。"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from engine import factors
from engine.dataset import atomic
from engine.reporting import save_json
from engine.sector_data import digest
from engine.paths import History, MAX_AGE, verify, FLOOR, PROFIT
from engine.regime import CASES, FALL, BREAK, exit_policy
from engine.ranking import folder

RISK_LOSS = .05
SHORT_LIMIT = 30  # 最迟发出退出信号的持仓日。受阻卖单仍按实际可成交日结算。
ROUNDS = 45
SIGNAL = ['first_pct', 'volatility_20', 'relative_5', 'sw3_momentum5', 'sector_flow',
          'turn', 'volume_ratio_5', 'market_ma20']
NAMES = ['age', 'gain', 'peak', 'drawdown', 'today', 'gap', 'body', 'last3', 'last5',
         'market', 'up', 'tail', 'market3', 'relative_today', 'relative_since_buy',
         'st'] + ['entry_' + k for k in SIGNAL]


def check_limit(max_age):
    if not 2 <= max_age <= SHORT_LIMIT:
        raise ValueError(f'短线模型的持仓上限须在 2 至 {SHORT_LIMIT} 个交易日之间')


def sale_grid(m):
    """从每个开盘起寻找首次可卖日，未成交用样本外哨兵标记。此表只生成标签。"""
    ok = m.active & (m.p > 0) & (m.o > 0)
    # 覆盖本项目沪深普通股票 10%/20% 限制，低价股也交给原有分币舍入逻辑处理。
    for t,j in zip(*np.nonzero(ok & ((m.o <= .95*m.p) | (m.p < 1)))):
        ok[t,j] = not m.reject(int(t), int(j), False)
    n = len(m.days)
    grid = np.where(ok, np.arange(n, dtype=np.int32)[:,None], n)
    return np.minimum.accumulate(grid[::-1], axis=0)[::-1]


def targets(opening, grid, t, j, *, horizon=1):
    """相对次日开盘退出，等 horizon 天的增量收益与随后三次卖出机会的下行风险。"""
    # 开盘受阻时比较实际能成交的两个价格。两种卖出各付一次同比例卖出费，作比后抵消。
    realized = grid[t[:,None]+np.arange(1,max(3,horizon)+2), j[:,None]]
    end = realized[:,-1]
    valid = end < len(grid)
    values = opening[realized[valid], j[valid,None]]
    ret = values[:,1:] / values[:,:1] - 1
    return valid, end[valid], ret[:,horizon-1], (ret[:,:3].min(axis=1).round(10) <= -RISK_LOSS).astype(float)


def market_state(m):
    """训练及收盘后推理共用的复权量价和市场行情。每行仅依赖当日及此前数据。"""
    valid = m.active & (m.c > 0) & (m.p > 0)
    change = np.divide(m.c, m.p, out=np.ones_like(m.c), where=valid)
    close = change.cumprod(axis=0)
    gap = np.divide(m.o, m.p, out=np.ones_like(m.o), where=m.p>0)
    opening = close / change * gap
    market_pool = valid & ~m.st
    market = np.where(market_pool, change-1, 0).sum(axis=1)/market_pool.sum(axis=1)
    up = ((change>1) & market_pool).sum(axis=1)/market_pool.sum(axis=1)
    tail = ((change<=.95) & market_pool).sum(axis=1)/market_pool.sum(axis=1)
    index = np.cumprod(1+market)
    return valid, change, close, gap, opening, market, up, tail, index


def state_features(m, state, d, b, c, age, peak_gain, entry_values):
    """d、b、c 分别为判断日、买入日、个股列。训练和实时验证按相同顺序组装特征。"""
    _, change, close, gap, opening, market, up, tail, index = state
    gain = close[d,c] / opening[b,c] - 1
    x = np.column_stack((np.full(len(d),age), gain, peak_gain, peak_gain-gain, change[d,c]-1,
         gap[d,c]-1, m.c[d,c]/m.o[d,c]-1, close[d,c]/close[d-3,c]-1,
         close[d,c]/close[d-5,c]-1, market[d], up[d], tail[d], index[d]/index[d-3]-1,
         change[d,c]-1-market[d], gain-(index[d]/index[b]-1), m.st[d,c],
         entry_values)).astype('float32')
    if not np.isfinite(x).all() or x.shape[1]!=len(NAMES):
        raise ValueError('持仓特征不完整')
    return x


def build(info, *, start=factors.HISTORY, until=None, max_age=MAX_AGE, min_age=1, horizon=1):
    """按信号日限制待预测区间。V7.4 只补早期候选的逐日退出预测，不改变原始训练集。"""
    check_limit(max_age)
    if not (1 <= min_age < max_age and 1 <= horizon <= max_age-min_age):
        raise ValueError('续持判断区间无效')
    path = verify(info)
    meta = json.loads((path/'design.json').read_text(encoding='utf8'))
    if (meta['dataset'] != info['sha256'] or meta['matrix'] != digest(path/'design.npz')
            or meta['names'] != factors.NAMES):
        raise ValueError('候选矩阵与 V7.1 版本不一致')
    stage1 = json.loads((path/'stage1.json').read_text(encoding='utf8'))
    if (stage1['stage1'] != meta['stage1'] or stage1['dataset'] != info['sha256']
            or not all(w['train_exit'] < w['first'] for w in stage1['windows'])):
        raise ValueError('初筛训练时间越界')
    with np.load(path/'design.npz') as raw:
        days, codes = raw['days'], raw['codes']
        entry = raw['z'][:,:,[factors.NAMES.index(k) for k in SIGNAL]]
    m = History(info, days)
    m.active = np.asarray(m.active, dtype=bool)
    m.st = np.asarray(m.st, dtype=bool)
    n = len(m.days)
    cols = pd.Index(m.code).get_indexer(codes.ravel()).reshape(codes.shape)
    assert (cols >= 0).all()
    state = market_state(m)
    valid, _, close, _, opening, *_ = state
    grid = sale_grid(m)
    s, k = np.indices(cols.shape, dtype=np.int32).reshape(2,-1)
    j = cols[s,k]
    # 用历史初筛的全部 200 只模拟买入。每个买入点轮流抽取约四分之一持仓日用于训练。
    # 预测则逐日覆盖所有候选，无需知道未来的实际卖出时间。
    bought = np.array([not m.reject(int(d+1), int(c), True) for d,c in zip(s,j)])
    peak = np.zeros(len(s))
    train, test = [], []
    # 到期日由规则直接发出卖单，无需再训练一次续持判断。
    for age in range(1, max_age):
        t = s+age
        active = (t<n) & bought
        a = np.flatnonzero(active)
        peak[a] = np.maximum(peak[a], close[t[a],j[a]] / opening[s[a]+1,j[a]] - 1)
        # 后段专用模型仍须累计买入以来的完整峰值。最长标签需再等一次开盘。
        if age < min_age:
            continue
        learn = active & (t>=5) & (t+max(3,horizon)+1<n) & ((age+k+2*s)%4==0)
        score = active & (s>=start)
        if until is not None:
            score &= s<until
        a = np.flatnonzero(learn | score)
        a = a[valid[t[a],j[a]] & (m.o[t[a],j[a]]>0)]
        d, b, c = t[a], s[a]+1, j[a]
        x = state_features(m,state,d,b,c,age,peak[a],entry[s[a],k[a]])
        use = learn[a]
        keep, last, extra, risk = targets(opening, grid, d[use], c[use],horizon=horizon)
        train.append((x[use][keep], last, extra, risk))
        use = score[a]
        # 验证集末端没有未来标签的股票也必须得到预测，禁止使用标签选取预测行。
        test.append((x[use], d[use], s[a][use], k[a][use]))
    m.reject.cache_clear()
    def stack(rows):
        return tuple(np.concatenate(col) for col in zip(*rows))
    return m.days, codes[start:], stack(train), stack(test)


def fit(x, last, extra, risk, boundary):
    # 所有三个风险观察点都在本轮第一天之前兑现才能进入模型。
    keep = last < boundary
    matrix = x[keep]
    models = {}
    for key, values in [('extra', np.clip(extra[keep], -.20, .20)), ('risk', risk[keep])]:
        ds = lgb.Dataset(matrix, label=values, feature_name=NAMES)
        models[key] = lgb.train(factors.parameters(key), ds, num_boost_round=ROUNDS)
    return models, int(keep.sum()), int(last[keep].max())


def model_dir(info, max_age, min_age=1, horizon=1):
    """研究权重按持仓上限隔离，默认版本和已封存的策略仍使用 hold。"""
    check_limit(max_age)
    if info.get('profile') and (max_age,min_age,horizon) != (MAX_AGE,1,1):
        raise ValueError('持仓上限无效或试图修改已封存方案')
    if (min_age,horizon)!=(1,1):
        return folder(info)/f'hold_{min_age}_{max_age}_h{horizon}'
    return folder(info)/('hold' if max_age == MAX_AGE else f'hold_{max_age}')


def train(info, *, max_age=MAX_AGE, min_age=1, horizon=1):
    root = model_dir(info, max_age,min_age,horizon)
    days, codes, training, test = build(info, max_age=max_age,min_age=min_age,horizon=horizon)
    x, t, s, k = test
    print('持仓样本', len(training[0]), '滚动预测', len(x), flush=True)
    root.mkdir(parents=True, exist_ok=True)
    windows = []
    shape = (*codes.shape, max_age-1)
    forecasts = {name:np.full(shape, np.nan, np.float32) for name in ('extra','risk')}
    for left in range(factors.HISTORY, len(days), factors.STEP):
        right = min(left+factors.STEP, len(days))
        use = (t>=left) & (t<right)
        if not use.any():
            continue
        models, count, last = fit(*training, left)
        assert last < left
        windows.append(dict(first=days[left], last=days[right-1], train_exit=days[last], rows=count))
        idx = s[use]-factors.HISTORY, k[use], t[use]-s[use]-1
        for name, model in models.items():
            forecasts[name][idx] = model.predict(x[use], num_threads=6)
        print('持仓滚动窗口', days[left], count, flush=True)
    assert all(np.isfinite(v).sum()==len(x) for v in forecasts.values())
    np.savez_compressed(root/'rolling.npz', codes=codes, days=days[factors.HISTORY:], **forecasts)
    # 最终模型单独保存，严禁用于上述历史预测。
    models, count, last = fit(*training, len(days))
    hashes = {'rolling.npz':digest(root/'rolling.npz')}
    for name, model in models.items():
        file = root/(name+'.txt')
        atomic(file, model.model_to_string().encode())
        hashes[file.name] = digest(file)
    save_json(root/'model.json',dict(features=NAMES, dataset=info['sha256'], windows=windows,
        hashes=hashes, loss=RISK_LOSS, rows=count, last=days[last], rounds=ROUNDS,
        max_age=max_age,min_age=min_age,horizon=horizon,candidates=digest(folder(info)/'path'/'design.npz')))


def predictions(info, *, max_age=MAX_AGE, min_age=1, horizon=1):
    root = model_dir(info, max_age,min_age,horizon)
    meta = json.loads((root/'model.json').read_text(encoding='utf8'))
    # 独立发布的推理包只保留候选矩阵指纹，训练矩阵仍归原实验管理。
    path = folder(info)/'path'
    matrix = (json.loads((path/'design.json').read_text(encoding='utf8'))['matrix']
              if info.get('profile') else digest(path/'design.npz'))
    if (meta.get('max_age',MAX_AGE)!=max_age or meta.get('min_age',1)!=min_age
            or meta.get('horizon',1)!=horizon or meta['dataset']!=info['sha256']
            or meta['features']!=NAMES or meta['loss']!=RISK_LOSS
            or meta['candidates']!=matrix
            or any(digest(root/f)!=h for f,h in meta['hashes'].items())):
        raise ValueError('持仓模型或候选矩阵版本变化，请重新训练')
    assert all(w['train_exit']<w['first'] for w in meta['windows'])
    with np.load(root/'rolling.npz') as f:
        return dict(f), meta


RISK_LIMIT = .15
SPLIT = CASES['confirm'][1]
WHOLE = CASES['protect'][1]


def decision(key, m, states, flags, forecast, *, max_age=MAX_AGE, weekly_forecast=None):
    check_limit(max_age)
    if max_age != MAX_AGE and key not in ('daily','time','risk','extra'):
        raise ValueError('仅整笔动态退出实验支持改变持仓上限')
    if weekly_forecast is not None and (key!='daily' or max_age<=MAX_AGE or (max_age-MAX_AGE)%5):
        raise ValueError('分段续持需要在原上限后按五个交易日分段')
    original = exit_policy(m, states, flags)
    if key == 'confirm':
        return original

    def decide(t, pos, row):
        age = t - pos['buy_t'] + 1
        j = pos['j']
        gain = round(float(pos['units'] * pos['last'] / (row['quantity'] * row['buy_price']) - 1), 10)
        if gain <= FLOOR:
            return '止损'
        if age >= max_age:
            return '到期'
        if key == 'time':
            return None
        if not m.active[t,j] or not (m.p[t,j]>0 and m.c[t,j]>0 and m.o[t,j]>0):
            return original(t, pos, row) if key in ('veto','loss','tail') else None
        # 第 20 日起每五个交易日重新批准一次续持。遇到停牌未能评估时，
        # 恢复交易后先补评。即使尚未到复评日，止损和三日风险仍逐日生效。
        if weekly_forecast is not None and age>=MAX_AGE:
            extra, risk = weekly_forecast(t, pos['buy_t']-1, m.code[j])
            if risk >= RISK_LIMIT:
                return '三日风险偏高'
            if age >= pos.get('review',MAX_AGE):
                if extra<=0:
                    return '五日续持收益非正'
                pos['review'] = age+5
            return None
        extra, risk = forecast(t, pos['buy_t']-1, m.code[j])
        danger = risk >= RISK_LIMIT
        sell = '三日风险偏高' if danger else ('续持收益非正' if extra<=0 else None)
        if key == 'daily':
            return sell
        if key == 'risk':
            return '三日风险偏高' if danger else None
        if key == 'extra':
            return '续持收益非正' if extra <= 0 else None
        if key in ('loss','veto'):
            reason = original(t, pos, row)
            if reason:
                return reason
            if key == 'loss' and age>=3 and gain<0 and danger and extra<=0:
                return '浮亏且续持不利'
            if key == 'veto' and pos.get('running'):
                return sell
            return None
        if key == 'tail' and pos['leg'] == 0:
            return original(t, pos, row)
        # 首次收盘达标前仍沿用原有止损和到期约束；达标后每天独立判断。
        if gain >= PROFIT:
            pos['armed'] = True
        if pos.get('armed'):
            if states[t] in (FALL,BREAK):
                return '市场转弱退出'
            return sell
        return None
    return decide


def lookup(p, m):
    np.testing.assert_array_equal(p['days'], m.days)
    indices = [{code:j for j,code in enumerate(codes)} for codes in p['codes']]
    def forecast(t, s, code):
        assert 1 <= t-s <= p['extra'].shape[-1]
        idx = s, indices[s][code], t-s-1
        extra, risk = p['extra'][idx], p['risk'][idx]
        if not np.isfinite(extra) or not 0 <= risk <= 1:
            raise ValueError(f'缺少持仓预测 {m.days[t]} {code}')
        return extra, risk
    return forecast
