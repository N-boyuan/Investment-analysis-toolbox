"""全池初筛、五日重排以及基准模型各周期的训练与预测。"""
from datetime import date
import duckdb
import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata

from engine import factors
from engine.factors import HISTORY, N_DAYS, CANDIDATES, STEP, TEST
from engine.dataset import DB, ROOT, atomic
from src.data.storage import WORKSPACE
from engine.sector_data import prepare_history, SRC, digest, load, OUT, FEATURES
from engine.reporting import save_json

HORIZONS = (1,3,5,10)
COMMON = TEST-(max(HORIZONS)-5)
PRIMARY = 5


def out(info):
    """训练模型、校验信息和历史预测，供评分和回放复用。"""
    return ROOT/'artifacts'/'v6'/f"{info['asof']}-{info['sha256'][:12]}"


def report_dir(info):
    """评分与回测共用版本目录，保持 HTML 和明细文件的相对链接。"""
    return WORKSPACE/'models'/'v6'/out(info).name


def ledger_dir(info):
    """单独保存每组回测的信号、交易和净值，重建报告与核验时按版本读取。"""
    return WORKSPACE/'models'/'backtests'/'v6'/out(info).name


def history(info,days):
    """还原与训练集对齐的行情，每列股票的成交开盘价用前收逐日衔接。"""
    with duckdb.connect(str(DB),read_only=True) as db:
        prepare_history(db,SRC,date.fromisoformat(info['warmup_from']),date.fromisoformat(info['asof']))
        q = db.execute("""select date,code, o/c as oc,c/p as cp from prices
                         where date>=? and active and v>0 and least(o,h,l,c,p)>0
                         order by date,code""",[str(days[0])[:10]]).df()
    q['adj'] = q.groupby('code').cp.cumprod()*q.oc
    prices = q.pivot(index='date',columns='code',values='adj')
    np.testing.assert_array_equal(prices.index[:-6].to_numpy(),days)
    return prices


def labels(prices,codes,h):
    """T+1 开盘到 T+1+h 开盘。不删除缺报候选，缺报仅跳过该标签。"""
    pos = prices.columns.get_indexer(codes.ravel()).reshape(codes.shape)
    if (pos<0).any():
        raise ValueError('候选代码与日线不匹配')
    a = prices.to_numpy()
    n = min(len(codes),len(a)-h-1)
    t = np.arange(n)[:,None]+1
    valid = np.ones_like(pos[:n],bool)
    for j in range(h+1):
        valid &= np.isfinite(a[t+j,pos[:n]])
    ret = np.full(pos.shape,np.nan)
    ret[:n] = np.where(valid,a[t+h,pos[:n]]/a[t,pos[:n]]-1,np.nan)
    return ret


def fit_first(x, dates, y):
    """初筛在每日整个合格池拟合收益分位。按日、代码排序，缺报不拟合。"""
    valid = np.isfinite(y)
    sample = y[valid]
    target = np.empty(len(sample),np.float32)
    _, starts = np.unique(dates[valid],return_index=True)
    for a,b in zip(starts,np.r_[starts[1:],len(sample)]):
        target[a:b] = (rankdata(sample[a:b])-.5)/(b-a)
    ds = lgb.Dataset(x[valid],label=target,feature_name=FEATURES)
    return lgb.train(dict(factors.PARAMS,objective='regression'),ds,num_boost_round=factors.FIRST_ROUNDS)


def features(info, *, folder=None, transform=factors.features, rolling_only=False):
    """直接从全池样本生成滚动候选，首个测试窗口的初筛模型同时用作固定对照。"""
    # 独立实验可以复用相同的历史初筛，同时隔离模型文件和二阶段因子。
    folder = out(info) if folder is None else folder
    x,d,e,y = load(info)
    days = np.unique(d)[-N_DAYS:]
    if len(days)!=N_DAYS or d[0]>=days[0] or (e[1:]<e[:-1]).any():
        raise ValueError('样本长度不足或交易日错序')
    cuts = np.r_[np.searchsorted(d,days),len(d)]
    ids = np.empty((N_DAYS,CANDIDATES),dtype=np.int64)
    raw = np.empty(ids.shape,dtype=float)
    windows = []
    def select(model, start, end, rows, scores):
        pred = model.predict(x[cuts[start]:cuts[end]],num_threads=6)
        if not np.isfinite(pred).all():
            raise ValueError('无效初筛预测')
        for t in range(start,end):
            a,b = cuts[t:t+2]-cuts[start]
            ix = np.argsort(-pred[a:b],kind='stable')[:CANDIDATES]
            rows[t],scores[t] = ix+cuts[t],pred[a:b][ix]
    for i in range(0,N_DAYS,STEP):
        stop = np.searchsorted(e,days[i])
        if not stop or e[stop-1]>=days[i]:
            raise ValueError('初筛训练时间越界')
        first = fit_first(x[:stop],d[:stop],y[:stop])
        select(first,i,i+STEP,ids,raw)
        if i==HISTORY and not rolling_only:
            frozen = ids.copy()
            frozen_raw = raw.copy()
            select(first,i,N_DAYS,frozen,frozen_raw)
            np.testing.assert_array_equal(frozen[i:i+STEP],ids[i:i+STEP])
        windows.append(dict(first=str(days[i])[:10],train_exit=str(e[stop-1])[:10]))
        print('全市场初筛',i+STEP,'/',N_DAYS,flush=True)
    # 部署使用独立的最终拟合，回测仅使用上面保存的历史预测。
    path = folder/'stage1.txt'
    atomic(path,fit_first(x,d,y).model_to_string().encode())
    audit = dict(stage1=digest(path),windows=windows,rounds=factors.FIRST_ROUNDS,dataset=info['sha256'])
    save_json(folder/'stage1.json',audit)
    with duckdb.connect() as db:
        db.execute("SET threads=3")
        code = db.execute("select code from read_parquet(?) order by date,code",
              [str(OUT/'datasets'/info['file'])]).fetchnumpy()['code'].astype('U9')
    def design(index,score):
        return np.stack([transform(x[a:b],idx-a,p) for a,b,idx,p in zip(cuts,cuts[1:],index,score)])
    z = design(ids,raw)
    if rolling_only:
        return days,z,code[ids],y[ids],audit
    fixed_z = design(frozen,frozen_raw)
    print('矩阵',z.shape,'固定初筛训练截止',windows[HISTORY//STEP]['train_exit'],flush=True)
    return days,z,code[ids],fixed_z,code[frozen],y[ids],audit


def fit(z,ret,names=factors.NAMES):
    mask = np.isfinite(ret)
    n = mask.sum(axis=1)
    if (n<2).any():
        raise ValueError('候选缺少有效收益')
    pct = (rankdata(ret,axis=1,nan_policy='omit')-.5)/n[:,None]
    targets = {'enhanced':pct[mask],'risk':(ret[mask]<=-factors.LOSS).astype(float)}
    x = z[mask]
    return {key:lgb.train(factors.parameters(key),lgb.Dataset(x,label=target,feature_name=names),
                          num_boost_round=factors.ROUNDS) for key,target in targets.items()}


def predict(models,z):
    val = {key:model.predict(z.reshape(-1,z.shape[-1]),num_threads=6).reshape(z.shape[:-1])
           for key,model in models.items()}
    return val['enhanced']-factors.PENALTY*val['risk'],val['risk']


def train(info):
    folder = out(info)
    folder.mkdir(parents=True,exist_ok=True)
    days,z,codes,fixed_z,fixed_codes,old_ret,audit = features(info)
    prices = history(info,days)
    cal = prices.index.to_numpy()
    for h in HORIZONS:
        ret = labels(prices,codes,h)
        if h==5:
            np.testing.assert_allclose(ret,old_ret,equal_nan=True,atol=1e-8)
            ret = old_ret
        predictions,risks,windows = [],[],[]
        for i in range(HISTORY,N_DAYS,STEP):
            # 信号 t 的兑现日在 t+h+1，要求严格小于 i。
            stop = i-h-1
            assert cal[stop+h]<days[i] and cal[stop+h+1]==days[i]
            models = fit(z[:stop],ret[:stop])
            if i==HISTORY:
                fixed,fixed_risk = predict(models,fixed_z[HISTORY:])
            score,risk = predict(models,z[i:i+STEP])
            predictions.append(score)
            risks.append(risk)
            stamp = lambda d: str(d)[:10]
            windows.append(dict(h=h,train_days=stop,rows=int(np.isfinite(ret[:stop]).sum()),
                 last_signal=stamp(days[stop-1]),last_exit=stamp(cal[stop+h]),
                 first=stamp(days[i]),last=stamp(days[min(i+STEP,HISTORY+COMMON)-1]),
                 stage1_exit=audit['windows'][i//STEP]['train_exit']))
        pred = np.vstack(predictions)
        np.testing.assert_allclose(fixed[:20],pred[:20])
        # 全量模型只用于之后的评分，不能回算上述交易记录。
        n = min(N_DAYS,len(cal)-h-1)
        refit = fit(z[:n],ret[:n])
        hashes = {}
        for key,model in refit.items():
            path = folder/f'h{h}_{key}.txt'
            atomic(path,model.model_to_string().encode())
            hashes[key] = digest(path)
        file = folder/f'h{h}.npz'
        np.savez(file,days=days[HISTORY:],codes=codes[HISTORY:],scores=pred,risks=np.vstack(risks),
            fixed=fixed,fixed_codes=fixed_codes[HISTORY:],fixed_risk=fixed_risk,
            returns=ret[HISTORY:],fixed_ret=labels(prices,fixed_codes,h)[HISTORY:],
            breadth=z[HISTORY:,0,factors.NAMES.index('market_ma20')],tail=z[HISTORY:,0,factors.NAMES.index('market_tail')])
        save_json(folder/f'h{h}.json',dict(dataset=info['sha256'],windows=windows,refit_days=n,
              refit_rows=int(np.isfinite(ret[:n]).sum()),hashes=hashes,predictions=digest(file),
              stage1=audit['stage1'],features=factors.NAMES,lightgbm=lgb.__version__))
        print('完成',h,'日',windows[0],flush=True)
