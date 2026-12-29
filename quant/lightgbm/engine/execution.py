"""按信号日收盘定量，次日开盘撮合。分批持仓，卖出失败保留原仓并顺延。"""
from datetime import date
from decimal import Decimal
from functools import lru_cache
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from engine.dataset import read_bars
from src.backtests.replay import open_rejection
from engine.reporting import csv
from engine.candidates import HORIZONS, COMMON, TEST, out, report_dir, ledger_dir
from engine.sector_data import digest

CASH = 5_000_000.
COST = .001
MODES = ('50','market','adaptive')


def quality(scores,ret,h,t):
    """以最近最多 60 个已兑现候选截面的平均秩相关衡量排序质量。T 当天开盘已知。"""
    stop = max(0,t-h)
    if stop<20:
        return np.nan
    s = slice(max(0,stop-60),stop)
    valid = np.isfinite(ret[s])
    a = rankdata(np.where(valid,scores[s],np.nan),axis=1,nan_policy='omit')
    b = rankdata(ret[s],axis=1,nan_policy='omit')
    a -= np.nanmean(a,axis=1,keepdims=True)
    b -= np.nanmean(b,axis=1,keepdims=True)
    den = np.sqrt(np.nansum(a*a,axis=1)*np.nansum(b*b,axis=1))
    ic = np.divide(np.nansum(a*b,axis=1),den,out=np.full(len(den),np.nan),where=den>0)
    return float(np.nanmean(ic)) if np.isfinite(ic).sum()>=20 else np.nan


def decision(mode,breadth,tail,ic):
    """各档只影响当日新增批次，存量持仓到期退出。"""
    if mode=='50':
        return 50,1.
    if breadth<.35 or tail>=.10:
        return 0,0.
    weight = .5 if breadth<.50 else 1.
    if mode=='market' or not np.isfinite(ic):
        return 50,weight
    if ic<=-.05:
        return 0,0.
    return (50 if ic<0 else 20 if ic<.03 else 10 if ic<.06 else 5),weight


def read_predictions(info,h):
    folder = out(info)
    m = json.loads((folder/f'h{h}.json').read_text())
    path = folder/f'h{h}.npz'
    if m['dataset']!=info['sha256'] or m['predictions']!=digest(path):
        raise ValueError('预测版本不匹配')
    with np.load(path) as f:
        return dict(f),m


class Market:
    def __init__(self,info, *, with_range=False):
        df,_ = read_bars(date.fromisoformat(info['asof']),TEST+6)
        self.load_bars(df,with_range)

    @classmethod
    def from_bars(cls,df):
        """逐日验证共享同一批行情，成交约束与年度回测一致。"""
        m = cls.__new__(cls)
        m.load_bars(df,True)
        return m

    def load_bars(self,df,with_range):
        fields = ['o','c','p','active','st'] + (['h','l'] if with_range else [])
        w = df.set_index(['date','code'])[fields].unstack()
        if with_range:
            self.high,self.low = (w[k].to_numpy(dtype=float,na_value=np.nan) for k in ['h','l'])
        self.days = w.index.strftime('%Y-%m-%d').tolist()
        self.code = w.o.columns.to_numpy()
        self.mapping = {c:i for i,c in enumerate(self.code)}
        self.o,self.c,self.p = (w[k].to_numpy(dtype=float,na_value=np.nan) for k in ['o','c','p'])
        self.active = w.active.eq(True).fillna(False).to_numpy()
        self.st = w.st.ne(False).fillna(True).to_numpy()

    @lru_cache(maxsize=200000)
    def reject(self,t,j,buy):
        if not self.active[t,j] or not (self.p[t,j]>0 and self.o[t,j]>0):
            return 'unavailable'
        bar = SimpleNamespace(day=date.fromisoformat(self.days[t]),code=self.code[j],trading=True,
              preclose=Decimal(str(round(self.p[t,j],2))),open_raw=Decimal(str(round(self.o[t,j],2))),st=self.st[t,j])
        return open_rejection(bar,1 if buy else -1)


def plans(mkt,p,h,fixed,mode, *, count=COMMON):
    prefix = 'fixed' if fixed else 'scores'
    scores = p[prefix]
    ret = p['fixed_ret' if fixed else 'returns']
    codes = p['fixed_codes' if fixed else 'codes']
    rows,orders = [],[]
    for t in range(count):
        assert mkt.days[t]==str(p['days'][t])[:10]
        ic = quality(scores,ret,h,t)
        b,l = p['breadth'][t],p['tail'][t]
        k,weight = decision(mode,b,l,ic)
        ids = np.argsort(-scores[t],kind='stable')[:k]
        rows.append(dict(day=mkt.days[t],entry=mkt.days[t+1],due=mkt.days[t+1+h],
                         ma20=b,tail=l,quality=ic,k=k,weight=weight))
        orders.append(([mkt.mapping[c] for c in codes[t,ids]],weight))
    return pd.DataFrame(rows),orders


def simulate(mkt,orders,h,cost, *, exit_rule=None, split_lots=None, assess_last=False):
    """T 收盘决策、T+1 撮合。可选 split_lots 按整批数拆分已成交的买单，明细按子仓返回。"""
    cash = np.full(h,CASH/h)
    holdings = []
    log = []
    curve = []
    fee = cost/2
    fees = 0.
    for t,day in enumerate(mkt.days):
        # 先按 T 收盘权益确定 T+1 指令，不能利用明日开盘价选股或定量。
        value = cash.copy()
        for pos in holdings:
            j = pos['j']
            if mkt.active[t,j] and mkt.c[t,j]>0 and mkt.p[t,j]>0:
                pos['units'] *= pos['last']/mkt.p[t,j]
                pos['last'] = mkt.c[t,j]
            value[pos['slot']] += pos['units']*pos['last']
        curve.append(dict(day=day,nav=value.sum()/CASH,exposure=1-cash.sum()/value.sum(),positions=len(holdings)))
        if t==len(mkt.days)-1 and not assess_last:
            break
        locked = np.zeros(h)
        if exit_rule is not None:
            for pos in holdings:
                row = log[pos['row']]
                # 首次发出退出信号后若未成交，持续重试，不能用后续信号撤销。
                if 'exit_reason' not in row:
                    why = exit_rule(t,pos,row)
                    if why:
                        row['exit_reason'] = why
                        pos['due'] = t+1
                    else:
                        locked[pos['slot']] += pos['units']*pos['last']
        # 前向验证可在最后一次收盘评估持仓，绝不模拟尚未发生的次日成交。
        if t==len(mkt.days)-1:
            break
        pending = []
        if t<len(orders):
            selected,weight = orders[t]
            slot = t%h
            # 延期持有的资金不能重复分配。次日实际现金仍按成交后余额检查。
            budget = max(0.,value[slot]-locked[slot])*weight/max(1,len(selected))
            if exit_rule is not None and budget==0:
                selected = []
            for j in selected:
                lot = 200 if mkt.code[j].startswith('sh.68') else 100
                qty = int(budget/(1+fee)/mkt.c[t,j]/lot)*lot
                pending.append((j,qty))
        # 到期卖出优先。买入受阻取消，卖出受阻下一开盘继续尝试。
        carry = []
        for pos in holdings:
            j,ix = pos['j'],pos['slot']
            if t+1<pos['due']:
                carry.append(pos)
                continue
            reason = mkt.reject(t+1,j,False)
            row = log[pos['row']]
            if reason:
                row['deferred'] += 1
                carry.append(pos)
                continue
            gross = pos['units']*pos['last']/mkt.p[t+1,j]*mkt.o[t+1,j]
            cash[ix] += gross*(1-fee)
            fees += gross*fee
            row.update(sell=mkt.days[t+1],sell_price=mkt.o[t+1,j],net=gross*(1-fee)/row['paid']-1,status='closed')
        holdings = carry
        for j,qty in pending:
            reason = 'lot' if not qty else mkt.reject(t+1,j,True)
            gross = qty*mkt.o[t+1,j]
            paid = gross*(1+fee)
            if not reason and paid>cash[slot]:
                reason = 'cash'
            log.append(dict(signal=day,code=mkt.code[j],quantity=qty,status=reason or 'open',deferred=0))
            if reason:
                continue
            fees += gross*fee
            cash[slot] -= paid
            # 只在整笔买单成交并扣款后拆分，不能用拆单绕过资金、股数或开盘限制。
            parts = [qty]
            if split_lots is not None:
                lot = 200 if mkt.code[j].startswith('sh.68') else 100
                parts = [n*lot for n in split_lots(qty//lot)]
                if sum(parts)!=qty or any(not isinstance(n,int) or n<=0 for n in parts):
                    raise ValueError('子仓须为正整数批且总股数不变')
            for leg,units in enumerate(parts):
                if leg:
                    log.append(log[-1].copy())
                log[-1].update(quantity=units,buy=mkt.days[t+1],buy_price=mkt.o[t+1,j],
                               paid=paid if units==qty else paid*(units/qty))
                # 次日收盘统一更新单位数。此处以除权参考前收为起点，避免重复除权。
                holdings.append(dict(slot=slot,j=j,units=units,last=mkt.p[t+1,j],buy_t=t+1,leg=leg,
                                     due=t+1+h if exit_rule is None else len(mkt.days),row=len(log)-1))
        assert cash.min()>=0
    curve = pd.DataFrame(curve)
    columns = ['signal','code','quantity','status','deferred','buy','buy_price','paid','sell','sell_price','net']
    log = pd.DataFrame(log,columns=columns+(['exit_reason'] if exit_rule is not None else []))
    done = log[log.status=='closed']
    metrics = dict(total=curve.nav.iloc[-1]-1,dd=(curve.nav/curve.nav.cummax()-1).min(),
             exposure=curve.exposure.mean(),cash_days=int((curve.positions==0).sum()),fees=fees,
             filled=log.buy.count(),closed=len(done),unclosed=int((log.status=='open').sum()),
             lots=int((log.status=='lot').sum()),cash_reject=int((log.status=='cash').sum()),
             blocked=int(log.status.isin(['limit_up','risk_warning','unavailable']).sum()),
             delayed=int((log.deferred>0).sum()),win=(done.net>0).mean(),mean=done.net.mean())
    return metrics,curve,log


# 左含右不含，使用未四舍五入的模型输出分组。
CUTS = {'risk':[.05,.10,.15,.20], 'score':[.40,.45,.48,.50]}


def bands(frame):
    """候选按原始标签统计，成交按扣费净收益统计。缺报价和未平仓均不当作零收益。"""
    for field,cuts in CUTS.items():
        fmt = '.0%' if field=='risk' else '.2f'
        labels = [format(v,fmt) for v in cuts]
        names = ['<'+labels[0]]+[a+'–'+b for a,b in zip(labels,labels[1:])]+['≥'+labels[-1]]
        if not np.isfinite(frame[field]).all():
            raise ValueError('历史评分缺失')
        bins = np.searchsorted(cuts,frame[field].to_numpy(),side='right')
        for i,band in enumerate(names+['合计']):
            rows = frame if i==len(names) else frame.loc[bins==i]
            valid = rows.loc[np.isfinite(rows.ret)]
            # 消除衔接价格连乘在 0 和 -5% 处的浮点尾差，仅影响分组统计。
            r = valid.ret.round(10)
            losses = r[r<0]
            yield dict(field=field,band=band,rows=len(rows),n=len(r),days=valid.signal.nunique(),
                       risk_mean=valid.risk.mean(),loss_count=len(losses),loss_rate=(r<0).mean(),
                       large_loss_rate=(r<=-.05).mean(),loss_mean=losses.mean(),
                       loss_median=losses.median(),mean_return=r.mean())


def outcome_stats(info):
    """只统计账户回放使用的共同信号日，拒单或缺失记录不能混入已平仓统计。"""
    folder = report_dir(info)
    stats = []
    for h in HORIZONS:
        p,_ = read_predictions(info,h)
        for regime in ('rolling','fixed'):
            keys = ('codes','scores','risks','returns') if regime=='rolling' else (
                'fixed_codes','fixed','fixed_risk','fixed_ret')
            data = {name:p[key][:COMMON].ravel() for name,key in zip(('code','score','risk','ret'),keys)}
            data['signal'] = np.repeat(p['days'][:COMMON].astype('datetime64[D]').astype(str),p[keys[0]].shape[1])
            candidates = pd.DataFrame(data)
            trades = pd.read_csv(ledger_dir(info)/f'{regime}-{h}-adaptive'/'trades.csv')
            closed = trades.loc[trades.status=='closed',['signal','code','net']]
            matched = closed.merge(candidates.drop(columns='ret'),on=['signal','code'],how='left',validate='1:1')
            if not np.isfinite(matched[['net','risk','score']].to_numpy()).all():
                raise ValueError('已平仓交易与历史预测不匹配')
            for sample,frame in [('candidates',candidates),('closed',matched.rename(columns={'net':'ret'}))]:
                stats.extend(dict(regime=regime,h=h,sample=sample,**row) for row in bands(frame))
    result = pd.DataFrame(stats)
    csv(folder/'outcomes.csv',result)
    return result


def evaluate(info):
    folder = report_dir(info)
    mkt = Market(info)
    rows,windows = [],[]
    for h in HORIZONS:
        p,m = read_predictions(info,h)
        windows.extend(m['windows'])
        for fixed in [True,False]:
            regime = 'fixed' if fixed else 'rolling'
            for mode in MODES:
                dest = ledger_dir(info)/f'{regime}-{h}-{mode}'
                days,orders = plans(mkt,p,h,fixed,mode)
                csv(dest/'signals.csv',days)
                for fee in (0.,COST,.002):
                    stats,curve,log = simulate(mkt,orders,h,fee)
                    if fee==COST:
                        csv(dest/'nav.csv',curve)
                        csv(dest/'trades.csv',log)
                    rows.append(dict(regime=regime,h=h,mode=mode,cost=fee,days=len(days),
                                     skipped=int((days.k==0).sum()),**stats))
        print(h,'日回放完成',flush=True)
    frame = pd.DataFrame(rows)
    csv(folder/'windows.csv',pd.DataFrame(windows))
    csv(folder/'summary.csv',frame)
    print(frame[frame.cost==COST][['regime','h','mode','total','dd','exposure','skipped','unclosed']].to_string(index=False))
    return frame


def annual_sharpe(nav):
    """用连续交易日的扣费账户净值计算。保留空仓日，年化 250 日，无风险利率取零。"""
    daily = nav.pct_change(fill_method=None).iloc[1:]
    if len(daily) < 2 or not np.isfinite(daily).all():
        return np.nan
    volatility = daily.std(ddof=1)
    return daily.mean() / volatility * np.sqrt(250) if volatility > 0 else np.nan


def interval(frame,dates):
    """按信号日对成组的交易做 20 日移动区块重采样，不假设同日股票独立。"""
    g = frame.assign(win=frame.net>0).groupby('signal').win.agg(['sum','size']).reindex(dates,fill_value=0)
    rng = np.random.default_rng(71)
    n = len(dates)
    starts = rng.integers(n,size=(2000,(n+19)//20))
    idx = ((starts[:,:,None]+np.arange(20))%n).reshape(2000,-1)[:,:n]
    wins,counts = g.to_numpy()[idx].sum(axis=1).T
    ok = counts>0
    return np.quantile(wins[ok]/counts[ok],[.025,.975])


def summarize(log,curve,dates):
    done = log[log.status=='closed']
    net = done.net
    low,high = interval(done,dates)
    byday = done.groupby('signal').net.mean()
    return dict(closed=len(done),wins=int((net>0).sum()),win=(net>0).mean(),lo=low,hi=high,
        mean=net.mean(),mean_gain=net[net>0].mean(),mean_loss=net[net<0].mean(),
        tail=(net<=-.05).mean(),worst=net.min(),days=len(byday),day_win=(byday>0).mean(),
        total=curve.nav.iloc[-1]-1,dd=(curve.nav/curve.nav.cummax()-1).min(),
        exposure=curve.exposure.mean(),open=(log.status=='open').sum())
