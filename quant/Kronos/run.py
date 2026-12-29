"""Kronos-mini 冻结表征 + 本地岭回归排序头。执行 python quant/Kronos/run.py all。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
from _shared.experiment import run, target, zscore
from Kronos.encoder import encode


def fit(data,out,device):
    # 标准化只在同日股票间进行，拟合仅用切分前已经兑现的收益排名。
    y = data['y']
    mask = np.isfinite(y)
    x = zscore(data['embedding'])[mask].astype('d')
    penalty = 0.05*len(x)
    w = np.linalg.solve(x.T@x + penalty*np.eye(x.shape[1]), x.T@target(y)[mask])
    np.save(out/'head.npy',w)


def predict(data,out,device):
    return zscore(data['embedding']) @ np.load(out/'head.npy')


if __name__=='__main__':
    run('Kronos',fit,predict,transform=encode)
