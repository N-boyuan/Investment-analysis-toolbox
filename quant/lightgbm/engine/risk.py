"""每日风险估计、动态退出标签和滚动训练。"""
import json

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

from engine import factors, holding
from engine.dataset import atomic
from engine.reporting import save_json
from engine.sector_data import digest, today_pool
from engine.execution import COST
from engine.ranking import folder
from engine.paths import History, MAX_AGE, verify, estimate, candidate_features
from engine.holding import decision, lookup, WHOLE, RISK_LIMIT

WARMUP = 80
THRESHOLD = .05
HEADS = ('win','gain','loss','underwater')
WEIGHTS = dict(net=.40, win=.30, payoff=.15, underwater=.15)


def rolling_exits(info, codes, *, max_age=MAX_AGE):
    """补算 V7.3 回测开始之前的持仓预测。早期也必须滚动拟合，禁止用最终权重倒推。"""
    prior, audit = holding.predictions(info, max_age=max_age)
    days, subset, training, test = holding.build(info, start=WARMUP, until=factors.HISTORY, max_age=max_age)
    np.testing.assert_array_equal(subset, codes[WARMUP:])
    np.testing.assert_array_equal(prior['codes'], codes[factors.HISTORY:])
    np.testing.assert_array_equal(prior['days'], days[factors.HISTORY:])
    data = dict(days=days,codes=codes)
    for key in ('extra','risk'):
        data[key] = np.full((*codes.shape,max_age-1), np.nan, dtype=np.float32)
        data[key][factors.HISTORY:] = prior[key]
    x,t,s,k = test
    windows = []
    for left in range(WARMUP, factors.HISTORY+max_age-1, factors.STEP):
        use = (t>=left) & (t<left+factors.STEP)
        if not use.any():
            continue
        models,n,last = holding.fit(*training,left)
        assert last<left
        windows.append(dict(first=days[left],train_exit=days[last],n=n))
        for key,model in models.items():
            data[key][s[use],k[use],t[use]-s[use]-1] = model.predict(x[use],num_threads=6)
        print('补算持仓预测',days[left],flush=True)
    return data, windows + audit['windows']


def single_trade(m, rule, s, j):
    """在可买入的条件下，从买入开盘到实际卖出开盘。卖出日开盘后的低点不计入浮亏。"""
    b = s+1
    if m.reject(b,j,True):
        return np.nan, np.nan, -1
    buy = m.o[b,j]
    row = dict(buy_price=buy,quantity=1)
    pos = dict(buy_t=b,j=j,units=1.,last=m.p[b,j])
    pending = False
    low = 1.
    for t in range(b,len(m.days)-1):
        if m.active[t,j] and m.c[t,j]>0 and m.p[t,j]>0:
            pos['units'] *= pos['last']/m.p[t,j]
            pos['last'] = m.c[t,j]
            if not m.low[t,j]>0:
                return np.nan,np.nan,-1
            low = min(low, pos['units']*m.low[t,j]/buy)
        pending = pending or rule(t,pos,row)
        if pending and not m.reject(t+1,j,False):
            gross = pos['units']*pos['last']/m.p[t+1,j]*m.o[t+1,j]/buy
            return gross*(1-COST/2)/(1+COST/2)-1, min(low,gross)-1, t+1
    return np.nan,np.nan,-1


def labels(info, days, codes, *, max_age=MAX_AGE):
    data, windows = rolling_exits(info,codes,max_age=max_age)
    m = History(info,days)
    rule = decision('daily',m,None,WHOLE,lookup(data,m),max_age=max_age)
    ret = np.full(codes.shape,np.nan)
    low = np.full_like(ret,np.nan)
    exits = np.full(codes.shape,-1,np.int32)
    for s in range(WARMUP,len(codes)):
        for k,code in enumerate(codes[s]):
            ret[s,k],low[s,k],exits[s,k] = single_trade(m,rule,s,m.mapping[code])
    m.reject.cache_clear()
    return m.days,ret,low,exits,windows


def fit(z,ret,low,exits,boundary, *, max_age=MAX_AGE):
    holding.check_limit(max_age)
    # 对四个目标共用相同的成熟期要求，延迟卖出仍未成交的样本不可训练。
    mask = ((np.arange(len(z))[:,None]+1+max_age<boundary)
            & (exits>=0) & (exits<boundary))
    x, y, trough = z[mask], ret[mask], low[mask]
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(trough).all():
        raise ValueError('可训练的路径样本不完整')
    all_rows = np.ones(len(y),bool)
    targets = dict(win=(all_rows,y>0), gain=(y>0,y), loss=(y<=0,y),
                   underwater=(all_rows,trough.round(10)<=-THRESHOLD))
    models = {}
    for key,(use,target) in targets.items():
        binary = key in ('win','underwater')
        data = lgb.Dataset(x[use],label=target[use].astype('float32'),feature_name=factors.NAMES)
        models[key] = lgb.train(factors.parameters('risk' if binary else 'enhanced'),data,
                                num_boost_round=factors.ROUNDS)
    return models, int(exits[mask].max()), len(y)


def metrics(values):
    """概率和条件均值合成收益，盈亏比无单位。按当日横截面分位加权，分数越大越优先。"""
    win = values['win']
    gain = np.maximum(values['gain'],0.)
    loss = np.minimum(values['loss'],-1e-6)
    risk = values['underwater']
    net = win*gain + (1-win)*loss
    data = dict(win=win,gain=gain,loss=loss,net=net,payoff=gain/(-loss),underwater=risk)
    if (not all(np.isfinite(v).all() for v in data.values()) or
            any(((v<0)|(v>1)).any() for v in (win,risk))):
        raise ValueError('风险预测超出范围')
    score = sum(weight*rankdata(-data[key] if key=='underwater' else data[key],axis=-1)
                for key,weight in WEIGHTS.items())
    return dict(data,score=score/win.shape[-1])


def config(info, *, max_age=MAX_AGE):
    path = verify(info)
    return dict(dataset=info['sha256'],features=factors.NAMES,threshold=THRESHOLD,
                weights=WEIGHTS,stop_age=max_age,cost=COST,risk_limit=RISK_LIMIT,
                stage1=digest(path/'stage1.txt'),hold=digest(holding.model_dir(info,max_age)/'rolling.npz'))


def model_dir(info, max_age):
    holding.check_limit(max_age)
    return folder(info)/('risk' if max_age == MAX_AGE else f'risk_{max_age}')


def train(info, *, max_age=MAX_AGE):
    holding.check_limit(max_age)
    path = verify(info)
    with np.load(path/'design.npz') as raw:
        days, codes, z = raw['days'],raw['codes'],raw['z']
    calendar,ret,low,exits,history = labels(info,days,codes,max_age=max_age)
    print('已兑现路径',np.isfinite(ret).sum(),flush=True)
    root = model_dir(info,max_age)
    root.mkdir(parents=True,exist_ok=True)
    windows, forecasts = [], []
    h = factors.HISTORY
    for left in range(h,len(days),factors.STEP):
        models,last,n = fit(z,ret,low,exits,left,max_age=max_age)
        assert last<left
        windows.append(dict(first=calendar[left],train_exit=calendar[last],n=n))
        forecasts.append(estimate(models,z[left:left+factors.STEP]))
        print('风险模型窗口',calendar[left],n,flush=True)
    values = metrics({k:np.concatenate([row[k] for row in forecasts]) for k in HEADS})
    # 样本实现值只用于核对，历史下单只使用滚动预测分数。
    np.savez_compressed(root/'rolling.npz',**values,days=days[h:],codes=codes[h:],
                        realized=ret[h:],low=low[h:],exits=np.where(exits[h:]>=0,exits[h:]-h,-1))
    hashes = {'rolling.npz':digest(root/'rolling.npz')}
    models,last,n = fit(z,ret,low,exits,len(calendar),max_age=max_age)
    for key,model in models.items():
        file = root/(key+'.txt')
        atomic(file,model.model_to_string().encode())
        hashes[file.name]=digest(file)
    save_json(root/'model.json',dict(config=config(info,max_age=max_age),windows=windows,hold_windows=history,
              hashes=hashes,last=calendar[last],rows=n))
    print('最终训练样本',n,flush=True)


def checked(info, *, max_age=MAX_AGE):
    root = model_dir(info,max_age)
    meta = json.loads((root/'model.json').read_text(encoding='utf8'))
    if meta['config']!=config(info,max_age=max_age) or any(digest(root/k)!=v for k,v in meta['hashes'].items()):
        raise ValueError('V7.4 风险模型或依赖版本变化，请重新训练')
    assert all(w['train_exit']<w['first'] for w in meta['windows']+meta['hold_windows'])
    return root


def score(info,day, *, max_age=MAX_AGE):
    if str(day)<info['asof']:
        raise ValueError('不能用最终风险模型回填历史')
    root = checked(info,max_age=max_age)
    actual,pool = today_pool(day)
    if str(day)!=actual:
        raise ValueError('当日风险评分缺少完整行情')
    def model(path):
        return lgb.Booster(model_str=path.read_text(encoding='utf8'))
    rows,z = candidate_features(pool,model(root.parent/'path'/'stage1.txt'))
    values = metrics(estimate({k:model(root/(k+'.txt')) for k in HEADS},z))
    for key,v in values.items():
        rows[key]=v
    rows['rank74'] = rankdata(-values['score'],method='ordinal')
    return rows.sort_values('rank74')
