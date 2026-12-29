"""初筛和重排共用参数，以及训练与评分共用的候选特征。"""
import numpy as np
from scipy.stats import rankdata
from engine.sector_data import FEATURES

TEST = 240
STEP = 20
HISTORY = 320
N_DAYS = HISTORY + TEST
CANDIDATES = 200
FIRST_ROUNDS = 30
PARAMS=dict(learning_rate=0.08,num_leaves=15,min_data_in_leaf=500,min_sum_hessian_in_leaf=80,
            max_bin=63,num_threads=6,seed=42,force_col_wise=True,deterministic=True,
            metric='None',verbosity=-1,lambda_l2=5.0)


BASIC = FEATURES + ['first_score','first_pct']
EXTRA = ['market_up','market_tail','market_move','market_dispersion','market_ma20',
         'sector_edge','sector_up_edge','sector_momentum_edge','sector_vs_sw1','sector_flow',
         'amount_pct','amount_share','close_location','price_volume','rel_strength_risk',
         'volume_accel','relative_20','market_risk_interaction']
NAMES = BASIC + EXTRA
ROUNDS = 60
LOSS = .05
PENALTY = .5


def features(x, ids, raw):
    """x 包含当天整个合格池，ids 是第一阶段挑出的行号。只使用 T 日已知字段。"""
    r, mom, bias, log = [x[:,FEATURES.index(f)] for f in ('return1','momentum_20','bias_20','log_amount')]
    y = x[ids]
    def col(name):
        return y[:,FEATURES.index(name)]
    mean = r.mean()
    up = (r>0).mean()
    above = (bias>0).mean()
    share = np.expm1(log.astype(float))
    share /= max(1.,share.sum())
    size = rankdata(log)[ids]/len(x)
    spread = r.std()
    constant = np.ones(len(ids))
    block = [raw,(rankdata(raw)-.5)/len(ids),constant*up,constant*(r<=-.05).mean(),
             constant*mean,constant*spread,constant*above,
             col('sw3_return')-mean,col('sw3_breadth')-up,col('sw3_momentum5')-x[:,FEATURES.index('momentum_5')].mean(),
             col('sw3_return')-col('sw1_return'),np.divide(share[ids],col('sw3_amount_share'),out=np.zeros(len(ids)),where=col('sw3_amount_share')>0),
             size,share[ids],(col('lower')+np.maximum(col('body'),0))/np.maximum(col('range'),1e-6),
             col('return1')*np.log1p(col('volume_ratio_5')),
             col('relative_5')/np.maximum(col('volatility_20'),.002),
             col('volume_ratio_20')-col('volume_ratio_3'),col('momentum_20')-mom.mean(),
             spread*col('volatility_20')]
    z = np.column_stack([y,*block]).astype('float32')
    if z.shape!=(CANDIDATES,len(NAMES)) or not np.isfinite(z).all():
        raise ValueError('候选因子缺失或维数错误')
    return z


def parameters(key):
    params = dict(PARAMS,learning_rate=.04,min_data_in_leaf=240,min_sum_hessian_in_leaf=10,
                  num_leaves=12,lambda_l2=10.,objective='regression')
    if key=='risk':
        params.update(objective='binary')
    return params
