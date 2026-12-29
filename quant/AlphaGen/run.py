"""AlphaGen 思路的公式搜索器。执行 python quant/AlphaGen/run.py all 导出因子和排名。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
from _shared.data import FEATURES, HOLD
from _shared.experiment import run, rank, target, zscore

OPS = ['均值','标准差','变化','相关','乘积','差']
LAGS = [3,5,10,16]


def formula(x, tokens):
    """可序列化的受限文法。相对名次在当日股票池内计算，禁止解析任意代码。"""
    op,field,other,window = tokens
    k = LAGS[window]
    a = x[:,:,-k:,field]
    b = x[:,:,-k:,other]
    if op==0:
        value = a.mean(-1)
    elif op==1:
        value = a.std(-1)
    elif op==2:
        value = a[:,:,-1]-a[:,:,0]
    elif op==3:
        value = (zscore(a,-1)*zscore(b,-1)).mean(-1)
    elif op==4:
        value = zscore(a[:,:,-1])*zscore(b.mean(-1))
    else:
        value = zscore(a[:,:,-1])-zscore(b.mean(-1))
    return zscore(rank(value))


def describe(tokens):
    op,field,other,window = tokens
    fields = FEATURES[field] + (('，'+FEATURES[other]) if op>=3 else '')
    return f'{LAGS[window]}日{OPS[op]}（{fields}）'


def ridge(factors,y,mask):
    mat = np.stack([f[mask] for f in factors],1).astype('d')
    return np.linalg.solve(mat.T@mat + len(mat)*0.05*np.eye(len(factors)),mat.T@y[mask])


def fit(data,out,device):
    """每轮采样一组公式。奖励为加入因子池后在训练期尾段的相关系数增量。"""
    x,raw = data['x'],data['y']
    y = target(raw)
    split = int(len(y)*0.75)
    valid = np.isfinite(raw)
    search = valid.copy()
    search[split-HOLD-1:] = False
    # 保留六个信号日间隔，搜索拟合端的最晚兑现日严格早于内层验证开始。
    truth = y[split:][valid[split:]]
    actions = [len(OPS),len(FEATURES),len(FEATURES),len(LAGS)]
    policy = [np.zeros(n) for n in actions]
    rng = np.random.default_rng(42)
    pool,selected,seen = [],[],set()
    best = 0.
    for epoch in range(14):
        probs = [np.exp(p-p.max())/np.exp(p-p.max()).sum() for p in policy]
        records = []
        for _ in range(16):
            token = tuple(int(rng.choice(n,p=p)) for n,p in zip(actions,probs))
            if token[0]<3:
                token = token[:2]+(0,token[3])
            if token in seen or (token[0]==3 and token[1]==token[2]):
                continue
            seen.add(token)
            f = formula(x,token)
            if any(abs((old*f).mean())>0.90 for old in pool):
                continue
            cand = pool+[f]
            w = ridge(cand,y,search)
            pred = sum(weight*item[split:] for weight,item in zip(w,cand))[valid[split:]]
            score = float(np.corrcoef(truth,pred)[0,1]) if pred.std()>1e-8 else -1.
            records.append((score-best,token,f))
        if not records:
            continue
        # REINFORCE，组内均值作为基线。每个位置学习独立的分类分布。
        rewards = np.array([row[0] for row in records])
        adv = (rewards-rewards.mean())/(rewards.std()+1e-6)
        for gain,(_,tok,_) in zip(adv,records):
            for i,a in enumerate(tok):
                if i==2 and tok[0]<3:
                    continue
                policy[i] += 0.8*gain*(np.eye(actions[i])[a]-probs[i])/len(records)
        gain,tok,value = max(records,key=lambda rec:rec[0])
        if gain>0.0001 or not pool:
            pool.append(value)
            selected.append(tok)
            best += gain
            print(f'{epoch+1} {describe(tok)} 组合验证相关 {best:.4f}',flush=True)
        if len(pool)==8:
            break
    weights = ridge(pool,y,valid)
    result = dict(tried=len(seen),inner_score=best,policy=[p.tolist() for p in policy],
                  factors=[dict(formula=describe(tok),tokens=tok,weight=float(w)) for tok,w in zip(selected,weights)])
    (out/'factors.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def predict(data,out,device):
    conf = json.loads((out/'factors.json').read_text(encoding='utf-8'))
    return sum(f['weight']*formula(data['x'],f['tokens']) for f in conf['factors'])


if __name__=='__main__':
    run('AlphaGen',fit,predict)
