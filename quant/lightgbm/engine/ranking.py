"""管理权重目录，训练候选重排模型并校验历史预测。"""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from engine import factors
from engine.dataset import ROOT, atomic
from engine.sector_data import FEATURES, digest
from engine.execution import read_predictions
from src.data.storage import WORKSPACE
from engine.reporting import save_json
from engine.candidates import features, fit, predict, HISTORY, STEP, N_DAYS, PRIMARY

REPORT = WORKSPACE/'models'/'strategies'
MOOD = ['median_return', 'rise_5pct', 'up_amount_share', 'breadth_5d', 'breadth_20d',
        'market_volume_5d', 'market_intraday', 'relative_breadth_5d']
SEASON = ['q1','q2','q3','q4']
NAMES = factors.NAMES + MOOD + SEASON
VARIANTS = {
    'base': factors.NAMES,
    'mood': factors.NAMES + MOOD,
    'quarter': factors.NAMES + SEASON,
    'both': NAMES,
}
LABELS = {'base':'V6 基准','mood':'新增大盘情绪','quarter':'新增季度','both':'情绪与季度'}


def folder(info, kind='model'):
    roots = {'model': ROOT/'artifacts', 'report': WORKSPACE/'models',
             'detail': WORKSPACE/'models'/'backtests'}
    # 仅 profiles.py 读取封存版本。普通训练和实验仍使用原来的路径。
    if info.get('profile'):
        parent = ROOT if kind=='model' else roots[kind]
        return parent/'strategies'/info['profile']/info['version']
    return roots[kind]/'v7'/f"{info['asof']}-{info['sha256'][:12]}"


def market_features(x, ids, raw):
    """交易日收盘截面，分母为当天合格股，不使用次日能否成交等未来信息。"""
    z = factors.features(x, ids, raw)
    def col(name):
        return x[:,FEATURES.index(name)]
    r = col('return1')
    amount = np.expm1(col('log_amount').astype(float))
    breadth5 = (col('momentum_5') > 0).mean()
    market = [np.median(r), (r >= .05).mean(), amount[r>0].sum()/max(amount.sum(),1.),
              breadth5, (col('momentum_20') > 0).mean(), np.median(col('volume_ratio_5')),
              np.median(col('body'))]
    # 以五日涨跌方向区分同一市场环境下的个股，避免重复 V6 的行业广度差。
    relative = (col('momentum_5')[ids]>0).astype(float) - breadth5
    return np.column_stack([z,np.broadcast_to(market,(len(ids),len(market))),relative]).astype('float32')


def calendar_features(days, z):
    """按信号日自然季度独热编码，四季度与一季度不作数值大小比较。"""
    q = np.eye(4,dtype='float32')[pd.DatetimeIndex(days).quarter-1]
    return np.concatenate([z,np.broadcast_to(q[:,None,:],(*z.shape[:2],4))],axis=2)


def select(z, variant):
    return z[..., [NAMES.index(name) for name in VARIANTS[variant]]]


def train(info):
    path = folder(info)
    path.mkdir(parents=True,exist_ok=True)
    days,market,codes,ret,audit = features(info,folder=path,transform=market_features,rolling_only=True)
    z = calendar_features(days,market)
    if not np.isfinite(z).all():
        raise ValueError('V7 特征存在非有限值')
    arrays = dict(days=days[HISTORY:], codes=codes[HISTORY:], returns=ret[HISTORY:],
                  breadth=z[HISTORY:,0,NAMES.index('market_ma20')],
                  tail=z[HISTORY:,0,NAMES.index('market_tail')])
    windows = []
    for i in range(HISTORY,N_DAYS,STEP):
        # 信号 T 的收益在 T+6 开盘才能确定，窗口第一天之前已兑现的样本才准训练。
        stop = i-PRIMARY-1
        windows.append(dict(first=str(days[i])[:10],last=str(days[i+STEP-1])[:10],
                            last_exit=str(days[stop+PRIMARY])[:10],
                            stage1_exit=audit['windows'][i//STEP]['train_exit']))
    hashes = {'stage1.txt':audit['stage1']}
    for variant,names in VARIANTS.items():
        block = select(z,variant)
        preds = []
        for i in range(HISTORY,N_DAYS,STEP):
            stop = i-PRIMARY-1
            models = fit(block[:stop],ret[:stop],names)
            preds.append(predict(models,block[i:i+STEP]))
        arrays[variant] = np.vstack([p[0] for p in preds])
        arrays[variant+'_risk'] = np.vstack([p[1] for p in preds])
        # 最终模型仅用于新行情推理，不能进入历史回测。
        for key,model in fit(block,ret,names).items():
            file = path/f'{variant}_{key}.txt'
            atomic(file,model.model_to_string().encode())
            hashes[file.name] = digest(file)
        print('完成重排',variant,len(names),'因子',flush=True)
    np.savez_compressed(path/'rolling.npz', **arrays)
    hashes['rolling.npz'] = digest(path/'rolling.npz')
    save_json(path/'training.json',dict(dataset=info['sha256'],features=VARIANTS,
              windows=windows,hashes=hashes,primary=PRIMARY,lightgbm=lgb.__version__))


def manifest(info):
    meta = json.loads((folder(info)/'training.json').read_text(encoding='utf8'))
    if meta['dataset']!=info['sha256'] or meta['features']!=VARIANTS:
        raise ValueError('样本或特征已变化，请重新训练 V7')
    return meta


def checked(info, meta, name):
    file = folder(info)/name
    if digest(file)!=meta['hashes'][name]:
        raise ValueError(f'{name} 校验失败')
    return file


def load_predictions(info):
    meta = manifest(info)
    for w in meta['windows']:
        if max(w['last_exit'],w['stage1_exit'])>=w['first']:
            raise ValueError('训练标签越过验证边界')
    with np.load(checked(info,meta,'rolling.npz')) as f:
        a = dict(f)
    # 若保留了同数据版本的 V6 预测，必须逐日复现原基准。
    from engine.candidates import out
    if not info.get('profile') and (out(info)/'h5.npz').exists():
        old,_ = read_predictions(info,PRIMARY)
        np.testing.assert_array_equal(a['codes'],old['codes'])
        np.testing.assert_array_equal(a['days'],old['days'])
        np.testing.assert_allclose(a['base'],old['scores'],atol=1e-9)
    return a
