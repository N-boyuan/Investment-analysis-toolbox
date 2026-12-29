"""HIST 轻量实现。执行 python quant/HIST/run.py all 可训练并评估。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.nn import functional as F
from _shared.data import FEATURES
from _shared.experiment import run, fit_network, predict_network


def cosine(a,b):
    return F.normalize(a,dim=-1) @ F.normalize(b,dim=-1).transpose(-1,-2)


def aggregate(h, matrix):
    """按归属汇聚概念，再用相似度把概念分配回每只股票。空概念没有权重。"""
    total = matrix.sum(1)
    centers = matrix.transpose(1,2) @ h / total.clamp_min(1).unsqueeze(-1)
    logits = 5*cosine(h,centers)
    mask = (total>0).unsqueeze(1)
    weights = logits.masked_fill(~mask,-1e4).softmax(-1)*mask
    return weights @ centers


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.gru = nn.GRU(len(FEATURES),width,batch_first=True)
        self.explicit = nn.Linear(width,width)
        self.hidden = nn.Linear(width,width)
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(width,width),nn.LeakyReLU(),
                                                  nn.Dropout(0.1),nn.Linear(width,1)) for _ in range(3)])

    def forward(self, x, market, group):
        b,n,l,f = x.shape
        _, state = self.gru(x.reshape(b*n,l,f))
        h = state[0].reshape(b,n,-1)
        # 每个申万三级只保留一个代表列。未分类的公司不会聚成虚构板块。
        same = (group[:,:,None]==group[:,None,:]) & (group[:,None,:]>=0)
        first = ~same.tril(-1).any(2)
        known = self.explicit(aggregate(h,(same & first[:,None,:]).float()))
        residual = h-known
        # 残差最相似的非自身邻居充当隐含概念中心，再加入中心自身。
        eye = torch.eye(n,dtype=torch.bool,device=x.device)
        sim = cosine(residual,residual).masked_fill(eye,-2)
        nearest = F.one_hot(sim.argmax(2),n).bool() & (sim>0)
        cluster = nearest | (eye & nearest.any(1)[:,None,:])
        latent = self.hidden(aggregate(residual,cluster.float()))
        return sum(m(v) for m,v in zip(self.heads,(known,latent,residual-latent))).squeeze(-1)


def fit(data,out,device):
    fit_network(Model(),data,out,device)


def predict(data,out,device):
    return predict_network(Model(),data,out,device)


if __name__=='__main__':
    run('HIST',fit,predict,normalize=True)
