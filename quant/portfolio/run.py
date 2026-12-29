"""运行组合对照实验或读取当天的原池组合信号。用法见同目录 README.md。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _shared.data import latest, HOLD
from _shared.evaluate import simulate
from portfolio.models import N, OUT, current_scores, dataset
from portfolio.rules import TOP, market_signal, select

# 在观察结果之前固定的实验组合。匹配仓位使用整段平均值，仅做事后归因。
LABEL = {'pool':'同池等权','kronos':'Kronos','blend':'四模型平均名次','guard':'Kronos 排弱'}
WEIGHT = {'full':'满仓','timed':'择时','matched':'固定仓位对照'}
FEE = 0.001


def diagnostics(scores,labels):
    """仅解释预测，按十分组汇总可兑现的开盘至开盘毛收益，不作为选股输入。"""
    rows = []
    for model,values in scores.items():
        order = np.argsort(-values,axis=1,kind='stable')
        returns = np.take_along_axis(labels,order,axis=1)
        buckets = returns.reshape(len(order),10,-1)
        rows.append(dict(model=model,**{f'g{i+1}':np.nanmean(buckets[:,i]) for i in range(10)}))
    return pd.DataFrame(rows)


def portfolio(d,choices,w,mode,tag,folder):
    """每组起点单独计费与记账。组合初始本金五等份，未启动部分持有现金。"""
    test = np.flatnonzero(d['test'])
    calendar = d['days'][test[0]:]
    navs,invested,stats = [],[],[]
    trades = []
    for shift in range(HOLD):
        signals = test[shift::HOLD]
        if mode=='matched':
            weights = np.full(len(w),w[signals].mean())
        elif mode=='timed':
            weights = w
        else:
            weights = np.ones(len(w))
        s,frame,ledger = simulate(d,choices,FEE,shift,allocation=weights)
        aligned = frame.set_index('day').reindex(calendar)
        navs.append(aligned.nav.fillna(1.).to_numpy())
        invested.append(aligned.invested.fillna(0.).to_numpy())
        stats.append(dict(strategy=tag,offset=shift,mean_target=weights[signals].mean(),**s))
        if len(ledger):
            ledger.insert(0,'sleeve',shift+1)
            trades.append(ledger)
    if trades and not tag.startswith('pool') and mode!='matched':
        ledger = pd.concat(trades).sort_values(['buy_date','sleeve','id'])
        ledger.to_csv(folder/f'{tag}_trades.csv',encoding='utf-8-sig',index=False,na_rep='NA',float_format='%.8g')
    nav = np.mean(navs,axis=0)
    exposure = np.mean(invested,axis=0)/nav
    row = dict(strategy=tag,total=nav[-1]-1,drawdown=(nav/np.maximum.accumulate(nav)-1).min(),
               exposure=exposure[1:].mean(),rounds=sum(s['rounds'] for s in stats),
               closed=sum(s['trades'] for s in stats),blocked=sum(s['skipped'] for s in stats),
               delayed=sum(s['delayed'] for s in stats),pending=sum(s['open'] for s in stats))
    return row,stats,nav,exposure


def study(early,refit=False):
    d,scores = dataset(early,refit)
    folder = OUT/('early' if early else 'primary')
    folder.mkdir(parents=True,exist_ok=True)
    test = np.flatnonzero(d['test'])
    if len(test)<HOLD or (np.diff(test)!=1).any() or min(test)<19 or test[-1]+HOLD+1>=len(d['days']):
        raise ValueError('信号日期缺失或不完整')
    chosen,_,votes = select(scores,d['cols'][test])
    risk = market_signal(d['market'])
    risk.insert(0,'day',d['days'])
    risk.iloc[test].to_csv(folder/'signals.csv',index=False,float_format='%.7g')
    all_rows,phases = [],[]
    curves = pd.DataFrame({'day':d['days'][test[0]:]})
    friction = []
    for method,picks in chosen.items():
        selection = np.full((len(d['days']),picks.shape[1]),-1,dtype=int)
        selection[test] = picks
        for mode in WEIGHT:
            tag = method+'_'+mode
            result,batches,nav,exposure = portfolio(d,selection,risk.target.to_numpy(),mode,tag,folder)
            curves[tag] = nav
            curves[tag+'_position'] = exposure
            phases.extend(batches)
            all_rows.append(result)
            # 费用压力测试只改变费率，保留原调仓名单与仓位。
            if mode=='timed' and method!='pool':
                for bps in (0,10,20):
                    per_shift = [s['total'] for s in batches] if bps==10 else [
                        simulate(d,selection,bps/10000,k,allocation=risk.target.to_numpy())[0]['total']
                        for k in range(HOLD)]
                    friction.append(dict(strategy=tag,one_way_bps=bps,total=np.mean(per_shift)))
    results = pd.DataFrame(all_rows).set_index('strategy')
    # 同口径比较两个持仓方案，避免把基准变化误记成模型收益。
    for method in chosen:
        for mode in WEIGHT:
            tag = method+'_'+mode
            results.loc[tag,'excess'] = results.loc[tag,'total']-results.loc['pool_'+mode,'total']
    if not early:
        # 验证新增路径的第一份资金可以复现此前相同起点、相同股票的结果。
        saved = json.loads((OUT.parent/'Kronos/n200/summary.json').read_text(encoding='utf-8'))
        if saved['top']==TOP and saved['cost_bps']==FEE*10000:
            for key,source in [('pool_full','baseline'),('kronos_full','fields')]:
                old = saved[source]
                new = next(s for s in phases if s['strategy']==key and s['offset']==0)
                for metric in ['total','drawdown','trades']:
                    if not np.isclose(old[metric],new[metric],atol=1e-8,rtol=1e-8):
                        raise ValueError(f'原结果复核失败 {key} {metric}')
    pd.DataFrame(friction).to_csv(folder/'costs.csv',index=False,float_format='%.10g')
    results.to_csv(folder/'summary.csv',float_format='%.10g')
    pd.DataFrame(phases).to_csv(folder/'offsets.csv',index=False,float_format='%.10g')
    curves.to_csv(folder/'nav.csv',index=False,float_format='%.10g')
    diagnostics(scores,d['y'][test]).to_csv(folder/'deciles.csv',index=False,float_format='%.8g')
    veto = (votes>=2)
    stats = dict(first=d['days'][test[0]],last=d['days'][test[-1]],end=d['days'][-1],
                 days=len(test),full=int((risk.target.iloc[test]==1).sum()),
                 cash=int((risk.target.iloc[test]==0).sum()),excluded=float(veto.sum(1).mean()),
                 changed=int((chosen['guard']!=chosen['kronos']).any(1).sum()))
    (folder/'period.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(stats)
    print(results[['total','drawdown','exposure','excess']].round(4).to_string())


def daily(refresh):
    """只复用分界日前模型与最近 35 日数据。清单是当期研究信号，不含持仓账户。"""
    d = latest(N,refresh=refresh)
    scores = current_scores(d)
    chosen,ranks,votes = select(scores,d['cols'])
    risk = market_signal(d['market_window']).iloc[-1]
    folder = OUT/'daily'
    folder.mkdir(parents=True,exist_ok=True)
    symbols = d['cols'][0]
    frame = pd.DataFrame(dict(day=d['days'][0],code=d['codes'][symbols],name=d['names'][symbols],
                              industry=d['sectors'][0],votes=votes[0],target=risk.target,
                              ma20_gap=risk.ma20_gap,breadth5=risk.breadth5))
    for name,r in ranks.items():
        frame[name+'_rank'] = r[0]
    for key in ('kronos','blend','guard'):
        frame[key+'_top'] = np.isin(symbols,chosen[key][0])
    filename = folder/f"{d['days'][0]}.csv"
    snapshot = frame.sort_values('Kronos_rank').to_csv(index=False,float_format='%.7g',lineterminator='\n')
    if filename.exists() and filename.read_text(encoding='utf-8-sig')!=snapshot:
        raise ValueError(f'该日已有不同信号，请先核对行情与模型版本，原文件未改动 {filename}')
    if not filename.exists():
        filename.write_text(snapshot,encoding='utf-8-sig',newline='\n')
    print(f"{d['days'][0]} 沪深等权偏离 MA20 {risk.ma20_gap:+.2%}，近五日平均上涨比例 {risk.breadth5:.2%}，"
          f"择时规则本次轮换资金目标 {risk.target:.0%}。")
    print(filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['test','daily'])
    parser.add_argument('--refresh',action='store_true',help='daily 时联网补齐最近 35 日')
    parser.add_argument('--refit',action='store_true',help='test 时强制重训早期窗口')
    args = parser.parse_args()
    torch.set_num_threads(5)
    if args.action=='daily':
        if args.refit:
            parser.error('日常评估不重训')
        torch.backends.mha.set_fastpath_enabled(False)
        daily(args.refresh)
    else:
        if args.refresh:
            parser.error('test 使用已经存档的评分和行情')
        study(False)
        study(True,args.refit)
        from portfolio.report import build
        build(OUT)


if __name__=='__main__':
    main()
