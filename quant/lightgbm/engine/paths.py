"""模拟收盘判断、下一开盘成交的持仓路径，生成标签并为每日候选排名。"""
import json
from scipy.stats import rankdata
from datetime import date
import duckdb
import lightgbm as lgb
import numpy as np

from engine import factors
from engine.dataset import DB, atomic
from engine.sector_data import FEATURES, SRC, today_pool, digest, prepare_history
from engine.reporting import save_json, csv, write_page
from engine.candidates import features, HISTORY, N_DAYS, STEP
from engine.execution import COST, Market
from engine.ranking import folder, load_predictions


def prepare(info):
    path = folder(info)/'path'
    path.mkdir(parents=True,exist_ok=True)
    days,z,codes,_,audit = features(info,folder=path,rolling_only=True)
    a = load_predictions(info)
    np.testing.assert_array_equal(days[HISTORY:],a['days'])
    np.testing.assert_array_equal(codes[HISTORY:],a['codes'])
    np.savez_compressed(path/'design.npz',days=days,z=z,codes=codes)
    save_json(path/'design.json',dict(dataset=info['sha256'],names=factors.NAMES,
        matrix=digest(path/'design.npz'),stage1=audit['stage1']))
    print('候选矩阵',z.shape,flush=True)


PROFIT = .01
FLOOR = -.05
MAX_AGE = 20


class History(Market):
    """用统一数据源补齐早于回测区间的训练行情，复用 Market.reject 的开盘判断。"""
    def __init__(self,info,days):
        with duckdb.connect(str(DB),read_only=True) as db:
            prepare_history(db,SRC,date.fromisoformat(info['warmup_from']),date.fromisoformat(info['asof']))
            bars = db.execute("""select date,code,o,c,p,l,active,st from prices
                                where date>=? order by date,code""",[str(days[0])[:10]]).df()
        wide = bars.set_index(['date','code']).unstack()
        np.testing.assert_array_equal(wide.index[:-6].to_numpy(),days)
        self.days = wide.index.strftime('%Y-%m-%d').tolist()
        self.code = wide.o.columns.to_numpy()
        self.mapping = {code:i for i,code in enumerate(self.code)}
        self.o,self.c,self.p = (wide[k].to_numpy(dtype=float,na_value=np.nan) for k in ['o','c','p'])
        self.low = wide.l.to_numpy(dtype=float,na_value=np.nan)
        self.active = wide.active.eq(True).fillna(False).to_numpy()
        self.st = wide.st.ne(False).fillna(True).to_numpy()


def reason(age,gain,profit=PROFIT,floor=FLOOR,limit=MAX_AGE):
    # 逐笔成交和单股标签的乘除次序不同，消除恰好触线时的浮点舍入误差。
    gain = round(float(gain),10)
    if gain>=profit:
        return '止盈'
    if gain<=floor:
        return '止损'
    if age>=limit:
        return '到期'
    return None


def path_label(m,t,j):
    """模拟一笔独立、等额、可成交的候选交易。实际账户另做整手和预算约束。"""
    buy = t+1
    if m.reject(buy,j,True):
        return np.nan,-1
    entry = m.o[buy,j]
    close = entry
    pending = False
    for k in range(buy,len(m.days)-1):
        if m.active[k,j] and m.p[k,j]>0 and m.c[k,j]>0:
            close *= m.c[k,j]/(entry if k==buy else m.p[k,j])
        pending = pending or reason(k-buy+1,close/entry-1)
        if pending and not m.reject(k+1,j,False):
            gross = close/entry*m.o[k+1,j]/m.p[k+1,j]
            return gross*(1-COST/2)/(1+COST/2)-1,k+1
    return np.nan,-1


def fit(z,ret,exits,end):
    # 只用完整经过 20 日观察期的信号，避免尾部只收录已快速止盈的交易。
    # 即使观察期已满，因受阻而在窗口之后才卖出的样本仍不可用于训练。
    safe = (np.arange(len(z))[:,None]+1+MAX_AGE<end)&(exits>=0)&(exits<end)
    x,y = z[safe],ret[safe]
    if len(y)==0 or not np.isfinite(y).all():
        raise ValueError('无有效训练标签')
    targets = {'win':(y>0).astype('float32'),'net':np.clip(y,-.2,.2)}
    models = {key:lgb.train(factors.parameters('risk' if key=='win' else 'enhanced'),
                     lgb.Dataset(x,label=label,feature_name=factors.NAMES),
                     num_boost_round=factors.ROUNDS) for key,label in targets.items()}
    return models,int(exits[safe].max()),len(x)


def estimate(models,z):
    return {k:m.predict(z.reshape(-1,z.shape[-1]),num_threads=6).reshape(z.shape[:-1])
            for k,m in models.items()}


def train(info):
    path = folder(info)/'path'
    meta = json.loads((path/'design.json').read_text(encoding='utf8'))
    if (meta['dataset']!=info['sha256'] or meta['names']!=factors.NAMES
        or meta['matrix']!=digest(path/'design.npz') or meta['stage1']!=digest(path/'stage1.txt')):
        raise ValueError('训练矩阵或初筛模型版本不匹配')
    with np.load(path/'design.npz') as f:
        days,z,codes = f['days'],f['z'],f['codes']
    m = History(info,days)
    ret = np.full(codes.shape,np.nan)
    exits = np.full(codes.shape,-1,dtype=int)
    for t,row in enumerate(codes):
        for col,code in enumerate(row):
            ret[t,col],exits[t,col] = path_label(m,t,m.mapping[code])
    print('可计算收益的候选交易',np.isfinite(ret).sum(),flush=True)
    windows,history = [],[]
    for i in range(HISTORY,N_DAYS,STEP):
        models,last,n = fit(z,ret,exits,i)
        windows.append(dict(first=m.days[i],last=m.days[i+STEP-1],train_exit=m.days[last],n=n))
        history.append(estimate(models,z[i:i+STEP]))
    pred = {k:np.concatenate([block[k] for block in history]) for k in ('win','net')}
    np.savez_compressed(path/'rolling.npz',**pred,days=days[HISTORY:],codes=codes[HISTORY:],
                        ret=ret[HISTORY:],exits=exits[HISTORY:]-HISTORY)
    hashes = {'stage1.txt':meta['stage1'],'rolling.npz':digest(path/'rolling.npz')}
    models,last,n = fit(z,ret,exits,len(m.days))
    for key,model in models.items():
        file = path/f'{key}.txt'
        atomic(file,model.model_to_string().encode())
        hashes[file.name] = digest(file)
    save_json(path/'model.json',dict(dataset=info['sha256'],names=factors.NAMES,hashes=hashes,
              windows=windows,profit=PROFIT,floor=FLOOR,max_age=MAX_AGE,cost=COST,rows=n,last=m.days[last]))
    print('滚动验证窗口',len(windows),'全量训练',n,flush=True)


def verify(info):
    path = folder(info)/'path'
    meta = json.loads((path/'model.json').read_text(encoding='utf8'))
    if (meta['dataset']!=info['sha256'] or meta['names']!=factors.NAMES or
        (meta['profit'],meta['floor'],meta['max_age'],meta['cost'])!=(PROFIT,FLOOR,MAX_AGE,COST)):
        raise ValueError('退出目标或训练版本变化')
    for k,h in meta['hashes'].items():
        if digest(path/k)!=h:
            raise ValueError(f'模型校验异常 {k}')
    assert all(w['train_exit']<w['first'] for w in meta['windows'])
    return path


def when(params):
    def decide(t,pos,row):
        price_return = pos['units']*pos['last']/(row['quantity']*row['buy_price'])-1
        return reason(t-pos['buy_t']+1,price_return,*params)
    return decide


def candidate_features(pool, first):
    """所有版本共用当日初筛和特征矩阵，按原始初筛顺序返回。"""
    valid = pool.loc[pool.reason.eq('')].sort_values('code').reset_index(drop=True)
    x = valid[FEATURES].fillna(0).to_numpy(dtype='float32')
    raw = first.predict(x,num_threads=6)
    ids = np.argsort(-raw,kind='stable')[:200]
    z = factors.features(x,ids,raw[ids])
    return valid.iloc[ids][['name','code','sector']].copy(), z


def rank_candidates(pool, first, models):
    """日常评分和隔离的历史回放共用排序，历史回放须另传当时可用的模型。"""
    rows,z = candidate_features(pool,first)
    g = estimate(models,z)
    rows['win_estimate'],rows['clipped_net_estimate'] = g['win'],g['net']
    rows['rank'] = rankdata(-g['win'],method='ordinal')
    return rows.sort_values('rank')


def score(info,end):
    path = verify(info)
    day,pool = today_pool(end)
    if day<info['asof']:
        raise ValueError('不得使用全量模型回填历史')
    def model(key):
        return lgb.Booster(model_str=(path/f'{key}.txt').read_text(encoding='utf8'))
    rows = rank_candidates(pool, model('stage1'), {k:model(k) for k in ('win','net')})
    dest = folder(info,'report')/'win'/'rankings'/day
    csv(dest/'scores.csv',rows)
    view = rows[['rank','name','code','sector','win_estimate','clipped_net_estimate']].copy()
    for k in ['win_estimate','clipped_net_estimate']:
        view[k] = view[k].map('{:.2%}'.format)
    view.columns = ['排名','简称','代码','行业','盈利估计','截尾净收益估计']
    write_page(dest/'index.html','V7.1 · 退出规则下的候选排名',f'<p>{day} · 预测对应 1% 止盈、5% 止损、最长 20 日的收盘判断规则。仅作研究，模型概率未经校准，不代表五日上涨概率或买卖指令。</p><a href="scores.csv">评分 CSV</a>'+view.to_html(index=False,border=0))
    print(dest/'index.html')
    return rows
