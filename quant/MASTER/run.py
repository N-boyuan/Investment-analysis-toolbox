"""MASTER 轻量实现。执行 python quant/MASTER/run.py all 可训练并评估。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from _shared.data import FEATURES, LENGTH
from _shared.experiment import run, fit_network, predict_network


class Model(nn.Module):
    """先按市场状态调节输入，再沿时间、同日股票两个方向传递信息。"""
    def __init__(self, width=16):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,len(FEATURES)))
        self.input = nn.Linear(len(FEATURES),width)
        self.position = nn.Parameter(torch.randn(LENGTH,width)*0.02)
        self.temporal = nn.TransformerEncoderLayer(width,2,2*width,0.1,batch_first=True,norm_first=True)
        self.cross = nn.TransformerEncoderLayer(width,2,2*width,0.1,batch_first=True,norm_first=True)
        self.query = nn.Linear(width,width,bias=False)
        self.readout = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,1))

    def forward(self, x, market, group):
        b,n,l,f = x.shape
        gate = self.gate(market).softmax(-1)*f
        h = self.input(x*gate[:,None,None,:]) + self.position
        h = self.temporal(h.reshape(b*n,l,-1)).reshape(b,n,l,-1)
        # 不同交易日不共享注意力。所有时点均在当前信号日或以前。
        h = self.cross(h.transpose(1,2).reshape(b*l,n,-1)).reshape(b,l,n,-1).transpose(1,2)
        att = (self.query(h)*h[:,:,-1:]).sum(-1)/h.shape[-1]**0.5
        pooled = (att.softmax(-1).unsqueeze(-1)*h).sum(2)
        return self.readout(pooled).squeeze(-1)


def fit(data,out,device):
    fit_network(Model(),data,out,device)


def predict(data,out,device):
    return predict_network(Model(),data,out,device)


if __name__=='__main__':
    run('MASTER',fit,predict,normalize=True)
