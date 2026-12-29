"""组合规则只接收截至信号日的行情与模型分数，不读取收益标签。"""
import numpy as np
import pandas as pd

TOP = 10
AUX = ('AlphaGen','HIST','MASTER')


def market_signal(market):
    """当日市场等权净值高于 20 日均线、5 日上涨比例均值超过一半，各给 50% 预算。"""
    market = np.asarray(market,dtype='d')
    if len(market)<20 or not np.isfinite(market[:,[0,2]]).all():
        raise ValueError('需要至少 20 天完整的市场收益率与上涨比例')
    # 只做向后滚动。每个窗口自行归一，确保 daily 与历史重放的运算相同。
    windows = np.lib.stride_tricks.sliding_window_view(market[:,0],20)
    levels = (1+windows).cumprod(1)
    distance = np.full(len(market),np.nan)
    distance[19:] = levels[:,-1]/levels.mean(1)-1
    breadth = pd.Series(market[:,2]).rolling(5).mean().to_numpy()
    weight = 0.5*(distance>0)+0.5*(breadth>0.5)
    weight[:19] = 0
    return pd.DataFrame(dict(ma20_gap=distance,breadth5=breadth,target=weight))


def select(scores,cols):
    """同日排名，1 代表第一。三个辅助模型中至少两个落入末 20% 才剔除。"""
    if any(s.shape!=cols.shape or not np.isfinite(s).all() for s in scores.values()):
        raise ValueError('模型分数形状或数值不一致')
    ranks = {k:pd.DataFrame(scores[k]).rank(axis=1,ascending=False).to_numpy() for k in ('Kronos',*AUX)}
    votes = sum((ranks[name]>cols.shape[1]*.8).astype('i') for name in AUX)
    blend = np.mean(list(ranks.values()),axis=0)
    guarded = np.where(votes>=2,np.inf,ranks['Kronos'])
    if np.any(np.isfinite(guarded).sum(1)<TOP):
        raise ValueError('排除后可用股票不足')
    def take(values):
        return np.take_along_axis(cols,np.argsort(values,axis=1,kind='stable')[:,:TOP],axis=1)
    return {'pool':cols,'blend':take(blend),'kronos':take(ranks['Kronos']),
            'guard':take(guarded)},ranks,votes
