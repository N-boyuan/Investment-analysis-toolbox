"""读取固定预测或在较早的时间窗口重训，绝不改写四个独立工具的权重。"""
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from _shared.data import HOME, CUT, path
from _shared.experiment import fingerprint, zscore
from AlphaGen import run as alpha
from HIST import run as hist
from MASTER import run as master
from Kronos import run as kronos

MODELS = {'Kronos':kronos,'AlphaGen':alpha,'HIST':hist,'MASTER':master}
N = 200
OUT = HOME/'portfolio'
# Kronos 固定版本于 2025-09-09 收盘后可用。早期回放的第一个信号在下一日收盘。
EARLY = '2025-09-10'


def inputs(name,d,stats):
    if name=='Kronos':
        return {'embedding':kronos.encode(d['candle'],d['stamp'],'cpu')}
    if name=='AlphaGen':
        return {'x':d['x']}
    mean,std = [np.asarray(stats[key],dtype='f') for key in ('mean','std')]
    return dict(x=zscore(d['x']),group=d['group'],market=((d['market']-mean)/(std+1e-6)).clip(-5,5))


def from_archives(d):
    """只读取预测列。按日期和代码对齐，完整性校验不使用未来收益填补任何评分。"""
    te = d['test']
    expected = pd.MultiIndex.from_arrays([np.repeat(d['days'][te],N), d['codes'][d['cols'][te]].ravel()])
    signature = fingerprint(d,d['train'])
    scores = {}
    for name in MODELS:
        root = HOME/name/f'n{N}'
        info = json.loads((root/'summary.json').read_text(encoding='utf-8'))
        if (info['training']['signature']!=signature or info['training']['last_exit']>=CUT
                or info['end']!=d['days'][-1] or info['source']!=json.loads(str(d['meta']))):
            raise ValueError(f'{name} 的历史样本不一致，请使用同一份数据重新运行 test')
        df = pd.read_csv(root/'scores.csv',usecols=['day','code','score']).set_index(['day','code'])
        if len(df)!=len(expected) or not df.index.is_unique:
            raise ValueError(f'{name} 缺行或重复')
        a = df.reindex(expected).score.to_numpy().reshape(-1,N)
        if not np.isfinite(a).all():
            raise ValueError(f'{name} 日期或代码不匹配')
        scores[name] = a
    return scores


def replay_scores(d,refit):
    """保持模型架构和超参，单独拟合一次截至 9 月 9 日已知的标签。"""
    train = (d['exit_day']!='') & (d['exit_day']<EARLY)
    test = (d['days']>=EARLY) & (d['exit_day']!='') & (d['exit_day']<CUT)
    if max(d['exit_day'][train])>=min(d['days'][test]) or max(d['exit_day'][test])>=CUT:
        raise ValueError('早期回放时间隔离失败')
    base = OUT/'replay_models'
    base.mkdir(parents=True,exist_ok=True)
    key = hashlib.sha256((fingerprint(d,train)+fingerprint(d,test)).encode()).hexdigest()
    cache = base/'scores.npz'
    if not refit and cache.exists():
        with np.load(cache,allow_pickle=False) as old:
            if key==str(old['key']):
                return test,{name:old[name] for name in MODELS}
    m = d['market'][train]
    stats = dict(mean=m.mean(0).tolist(),std=m.std(0).tolist())
    scores = {}
    for name,module in MODELS.items():
        root = base/name
        root.mkdir(exist_ok=True)
        np.random.seed(42)
        torch.manual_seed(42)
        # 映射逐样本计算或同日标准化，未来日期不会改变此前表征。
        x = inputs(name,d,stats)
        fit_x = {k:a[train] for k,a in x.items()}
        fit_x['y'] = d['y'][train]
        module.fit(fit_x,root,'cpu')
        scores[name] = module.predict({k:a[test] for k,a in x.items()},root,'cpu')
        print(f'{name} 早期回放已独立拟合',flush=True)
    info = dict(signature=key,market_stats=stats,train_first=min(d['days'][train]),
                train_last=max(d['days'][train]),last_exit=max(d['exit_day'][train]),
                samples=int(np.isfinite(d['y'][train]).sum()),first=min(d['days'][test]),
                last=max(d['days'][test]),end=max(d['exit_day'][test]))
    (base/'training.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    np.savez(base/'scores.tmp.npz',key=key,**scores)
    (base/'scores.tmp.npz').replace(cache)
    return test,scores


def dataset(early=False,refit=False):
    with np.load(path(N),allow_pickle=False) as raw:
        d = dict(raw)
    if early:
        test,scores = replay_scores(d,refit)
        end = int(np.searchsorted(d['days'],CUT))
        d['test'] = test
        for k in ('days','x','test','market','y','cols','overnight','intraday','buy','sell','raw_open','exit_day'):
            d[k] = d[k][:end]
    else:
        if min(d['days'][d['test']])<=CUT:
            raise ValueError('回测起始日异常')
        scores = from_archives(d)
    return d,scores


def current_scores(d):
    scores = {}
    signatures = set()
    for name,module in MODELS.items():
        root = HOME/name/f'n{N}'
        info = json.loads((root/'training.json').read_text(encoding='utf-8'))
        signatures.add(info['signature'])
        if info['last_exit']>=min(CUT,d['days'][-1]):
            raise ValueError('权重的训练日期晚于允许范围')
        scores[name] = module.predict(inputs(name,d,info['market_stats']),root,'cpu')
    if len(signatures)!=1:
        raise ValueError('四个模型使用了不同训练样本')
    return scores
