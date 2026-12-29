"""独立组合账户。标签只用于排名统计，订单执行按每日行情逐步推进。"""
import json
import numpy as np
import pandas as pd
from .data import HOLD
from .experiment import rank


def simulate(d, selection, cost, offset=0, *, allocation=None):
    """每五个交易日使用一次前夜的名单。按收盘盯市，复权用前收衔接。"""
    signal = np.flatnonzero(d['test'])[offset::HOLD]
    if allocation is not None:
        allocation = np.asarray(allocation, dtype=float)
        if allocation.shape != (len(d['days']),) or not np.all((allocation>=0)&(allocation<=1)):
            raise ValueError('每个交易日需提供一个介于 0 和 1 之间的目标仓位')
    invested = [0.0]
    schedule = {int(s)+1:int(s) for s in signal}
    days = d['days']
    cash = 1.0
    active = {}
    trades,nav = [],[]
    denied = delayed = 0
    nav.append((days[signal[0]],cash))
    for i in range(signal[0]+1,len(days)):
        for j,item in list(active.items()):
            item['value'] *= float(d['overnight'][i,j])
            if i>=item['due']:
                if d['sell'][i,j]:
                    after = item['value']*(1-cost)
                    cash += after
                    item['record'].update(sell_date=days[i],sell_open=round(float(d['raw_open'][i,j]),2),
                                          net=after/item['basis']-1)
                    del active[j]
                elif i==item['due']:
                    delayed += 1
        if i in schedule:
            s = schedule[i]
            choices = selection[s]
            # 仅使用前夜目标仓位。无法卖出的旧仓占用风险额度，空仓信号不记作拒单。
            weight = 1.0 if allocation is None else allocation[s]
            frozen = sum(item['value'] for item in active.values())
            budget = max(0.0,cash*weight-frozen*(1-weight))
            if budget<=1e-12:
                choices = ()
            lot = budget / max(1,len(choices))
            for j in choices:
                if not d['buy'][i,j] or j in active or lot<=1e-12:
                    denied += 1
                    continue
                cash -= lot
                rec = dict(id=len(trades)+1,name=d['names'][j],code=d['codes'][j],signal=days[s],
                           buy_date=days[i],buy_open=round(float(d['raw_open'][i,j]),2),sell_date=None,sell_open=None,net=None)
                active[j] = dict(due=i+HOLD,basis=lot,value=lot/(1+cost),record=rec)
                trades.append(rec)
        for j,item in active.items():
            item['value'] *= float(d['intraday'][i,j])
        invested.append(sum(item['value'] for item in active.values()))
        nav.append((days[i],cash+invested[-1]))
    frame = pd.DataFrame(nav,columns=['day','nav'])
    if allocation is not None:
        frame['invested'] = invested
    closed = np.array([t['net'] for t in trades if t['net'] is not None])
    dd = frame.nav/frame.nav.cummax()-1
    return dict(total=float(frame.nav.iloc[-1]-1),drawdown=float(dd.min()),
                win=float((closed>0).mean()) if closed.size else None,
                average=float(closed.mean()) if closed.size else None, trades=len(closed),
                skipped=denied,delayed=delayed,open=len(active),rounds=len(signal),
                entry=days[signal[0]+1],planned_exit=days[signal[-1]+HOLD+1]),frame,pd.DataFrame(trades)


def evaluate(d,scores,name,out,top,bps):
    """用完整的 T 日股票池排名，不剔除次日无法买入者。"""
    te = d['test']
    cols = d['cols']
    order = np.argsort(-scores,axis=1,kind='stable')
    selected = np.take_along_axis(cols,order[:,:top],axis=1)
    cost = bps/10000
    stats,nav,trades = simulate(d,selected,cost)
    base,baseline,_ = simulate(d,cols,cost)
    # 只改变手续费，名单、成交约束和起点不变。
    free = simulate(d,selected,0)[0]
    free_base = simulate(d,cols,0)[0]
    nav['baseline'] = baseline.nav
    # 同日 Spearman 仅用两端可交易标签。交易账户完全独立，不读取标签。
    y = d['y'][te]
    a = rank(np.where(np.isfinite(y),scores[te],np.nan))
    b = rank(y)
    ic = pd.DataFrame(a).corrwith(pd.DataFrame(b),axis=1)
    if not ic.notna().any():
        raise ValueError('没有可计算的排名相关性')
    pd.DataFrame({'day':d['days'][te],'rank_ic':ic,'valid':np.isfinite(y).sum(1)}).to_csv(out/'ic.csv',index=False)
    pd.DataFrame({'day':np.repeat(d['days'][te],cols.shape[1]),'code':d['codes'][cols[te]].ravel(),
                  'score':scores[te].ravel(),'gross_5d':y.ravel()}).to_csv(
                      out/'scores.csv',index=False,float_format='%.8g',na_rep='NA')
    nav.to_csv(out/'nav.csv',index=False,float_format='%.10g')
    trades.to_csv(out/'trades.csv',index=False,float_format='%.8g',na_rep='NA',encoding='utf-8-sig')
    offsets = []
    for shift in range(min(HOLD,int(te.sum()))):
        s = simulate(d,selected,cost,shift)[0] if shift else stats
        ref = simulate(d,cols,cost,shift)[0] if shift else base
        offsets.append(dict(offset=shift,start=s['entry'],total=s['total'],base=ref['total'],
                            excess=s['total']-ref['total']))
    info = json.loads((out/'training.json').read_text(encoding='utf-8'))
    summary = dict(name=name,training=info,source=json.loads(str(d['meta'])),pool=cols.shape[1],top=top,
                   cost_bps=bps,first=d['days'][te][0],last=d['days'][te][-1],end=d['days'][-1],
                   ic=float(ic.mean()),positive_ic=float((ic.dropna()>0).mean()),ic_days=int(ic.count()),
                   fields=stats,baseline=base,no_cost=free['total'],base_no_cost=free_base['total'],
                   offsets=offsets,excess=stats['total']-base['total'])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(f"{name} 净收益 {stats['total']:.2%}，同池等权 {base['total']:.2%}，最大回撤 {stats['drawdown']:.2%}，日均 Rank IC {ic.mean():.4f}")
