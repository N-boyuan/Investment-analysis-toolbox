"""各工具只负责拟合和预测。这里控制日期隔离、可复用权重和输出路径。"""
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from .data import HOME, CUT, path, prepare, latest as load_latest


def fingerprint(d,mask):
    """按股票代码核对样本，避免新增股票改变列号时触发误判。"""
    sig = hashlib.sha256(d['codes'][d['cols'][mask]].tobytes())
    for key in ('days','x','market','group','y','candle'):
        sig.update(d[key][mask].tobytes())
    return sig.hexdigest()


def rank(x):
    """横截面平均秩，同值并列，不可交易的标签保留为空。"""
    return pd.DataFrame(x).rank(axis=1,pct=True).to_numpy('f')


def zscore(x, axis=1):
    return ((x-x.mean(axis, keepdims=True))/(x.std(axis,keepdims=True)+1e-6)).clip(-5,5)


def target(y):
    r = rank(y)
    return np.nan_to_num((r-np.nanmean(r,1,keepdims=True))*3.4641)


def fit_network(model, data, out, device, *, epochs=5):
    """以交易日为批次，不能打散同日股票。固定训练轮数，不用测试收益挑选参数。"""
    model.to(device)
    x = torch.from_numpy(data['x'])
    market = torch.from_numpy(data['market'])
    group = torch.from_numpy(data['group'])
    y = torch.from_numpy(target(data['y']))
    valid = torch.from_numpy(np.isfinite(data['y']))
    opt = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.01)
    for epoch in range(epochs):
        loss_sum = 0
        for b in torch.randperm(len(x)).split(8):
            pred = model(x[b].to(device),market[b].to(device),group[b].to(device))
            loss = ((pred-y[b].to(device))**2)[valid[b].to(device)].mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
            loss_sum += loss.item()*len(b)
        print(f'第 {epoch+1} 轮，训练 MSE {loss_sum/len(x):.5f}',flush=True)
    torch.save(model.cpu().state_dict(),out/'weights.pt')


@torch.inference_mode()
def predict_network(model, data, out, device):
    model.load_state_dict(torch.load(out/'weights.pt',map_location='cpu',weights_only=True))
    model.to(device).eval()
    values = []
    for start in range(0,len(data['x']),8):
        args = [torch.from_numpy(data[k][start:start+8]).to(device) for k in ('x','market','group')]
        values.append(model(*args).cpu().numpy())
    return np.concatenate(values)


def run(name, fit, predict, transform=None, normalize=False):
    parser = argparse.ArgumentParser(description=f'{name} 沪深日频选股')
    parser.add_argument('action',choices=['all','train','test','daily'],nargs='?',default='all')
    parser.add_argument('--universe', type=int, default=200)
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--cost-bps', type=float, default=10, help='每次单边成本，单位为万分之一')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--refresh',action='store_true',help='通过 src 刷新行情并重建数据集')
    parser.add_argument('--all-stocks',action='store_true',help='daily 专用，扩展到所有合格沪深 A 股')
    args = parser.parse_args()
    if args.all_stocks and args.action!='daily':
        parser.error('--all-stocks 只支持 daily')
    if not 1 <= args.top <= args.universe or not 0 <= args.cost_bps < 10000:
        parser.error('持仓数量或费率无效')
    torch.set_num_threads(args.threads)
    np.random.seed(42)
    torch.manual_seed(42)
    out = HOME/name/f'n{args.universe}'
    out.mkdir(parents=True,exist_ok=True)
    record = out/'training.json'
    start = time.perf_counter()
    training = args.action in ('train','all')
    if not training:
        info = json.loads(record.read_text(encoding='utf-8'))
    if args.action=='daily':
        # 避免推理时创建多头注意力的完整权重矩阵。
        torch.backends.mha.set_fastpath_enabled(False)
        d = load_latest(None if args.all_stocks else args.universe,args.refresh)
    else:
        if args.refresh or not path(args.universe).exists():
            prepare(args.universe, refresh=args.refresh)
        with np.load(path(args.universe), allow_pickle=False) as dataset:
            d = dict(dataset)
        tr,te = d['train'],d['test']
        if not (np.all((d['exit_day'][tr]<CUT)&(d['exit_day'][tr]!='')) and np.all(d['days'][te]>CUT)):
            raise ValueError('分界日校验失败')
        signature = fingerprint(d,tr)
        if not training and signature!=info['signature']:
            raise ValueError('训练样本发生变化，请重新训练或恢复原始数据集')
        if training:
            market = d['market'][tr]
            stats = dict(mean=market.mean(0).tolist(),std=market.std(0).tolist())
    if not training:
        stats = info['market_stats']
    # 模型只能看到自己的输入，测试期不向模型传标签及交易可用性。
    features = {k:d[k] for k in ('x','market','group')}
    if normalize:
        mean,std = [np.asarray(stats[k],dtype='f') for k in ('mean','std')]
        features['market'] = ((d['market']-mean)/(std+1e-6)).clip(-5,5)
        features['x'] = zscore(d['x'])
    if transform:
        # 冻结模型逐窗口提取表征，无跨日期拟合。
        features = {'embedding':transform(d['candle'],d['stamp'],args.device)}
    if training:
        train_data = {k:v[tr] for k,v in features.items()}
        train_data['y'] = d['y'][tr]
        fit(train_data,out,args.device)
        info = dict(tool=name,first=d['days'][tr][0],last=d['days'][tr][-1],last_exit=d['exit_day'][tr][-1],
                    samples=int(np.isfinite(train_data['y']).sum()),days=int(tr.sum()),device=args.device,
                    seconds=round(time.perf_counter()-start,2),signature=signature,seed=42,market_stats=stats)
        record.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f"{name} 训练样本 {info['samples']}，最后兑现日 {info['last_exit']}，本次耗时 {info['seconds']} 秒",flush=True)
    if args.action=='train':
        return
    scores = predict(features,out,args.device)
    if scores.shape != d['cols'].shape or not np.isfinite(scores).all():
        raise ValueError('评分形状或数值异常')
    order = np.argsort(-scores[-1],kind='stable')
    col = d['cols'][-1,order]
    latest = pd.DataFrame({'日期':d['days'][-1],'排名':np.arange(len(order))+1,'代码':d['codes'][col],
                           '简称':d['names'][col],'申万三级':d['sectors'][-1,order],'模型分数':scores[-1,order]})
    filename = 'daily_all.csv' if args.all_stocks else 'daily.csv'
    print(f'评分范围 {len(order)} 只，结果写入 {filename}')
    latest.to_csv(out/filename,index=False,encoding='utf-8-sig',float_format='%.7g')
    print(latest.head(5).to_string(index=False),flush=True)
    if args.action!='daily':
        from .evaluate import evaluate
        evaluate(d, scores, name, out, args.top, args.cost_bps)
    print(out)
