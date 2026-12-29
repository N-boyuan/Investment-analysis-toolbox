"""固定信号日 TOP10，并按交易所交易日检查观察名单与 V7.1 退出路径。"""
from datetime import date, datetime
from decimal import Decimal
from types import SimpleNamespace
import os
import tempfile

import duckdb
import numpy as np
import pandas as pd

from engine.dataset import DB
from src.data.storage import CN, WORKSPACE
from src.backtests.replay import open_rejection
from engine.execution import COST
from engine.paths import reason

ROOT = WORKSPACE / 'models' / 'top10'
FIELDS = ['rank','name','code','sector','win_estimate','clipped_net_estimate']


def check(frame, day, kind):
    if (frame['rank'].tolist()!=list(range(1,11)) or not frame.code.is_unique
            or not frame.code.str.fullmatch(r'(sh|sz)\.[0-9]{6}').all()
            or not frame.day.eq(day).all() or not frame.kind.eq(kind).all()
            or not frame.win_estimate.between(0,1).all()
            or not np.isfinite(frame.clipped_net_estimate).all()
            or not frame.close.gt(0).all() or not frame.trained_through.le(day).all()):
        raise ValueError(f'{day} 存档字段、模型日期或排名异常')


def archive(day, ranking, model, cutoff, kind='records', signals=None, root=ROOT):
    """首次落盘后只读。先写完整临时文件，再以独占方式发布，重跑不能覆盖历史预测。"""
    dest = root/kind/f'{day}.csv'
    if dest.exists():
        check(pd.read_csv(dest), day, kind)
        return dest
    if kind not in ('records','replay') or day!=date.fromisoformat(day).isoformat():
        raise ValueError('存档来源或日期异常')
    frame = ranking.sort_values('rank').iloc[:10][FIELDS].copy()
    with duckdb.connect(str(DB), read_only=True) as db:
        quotes = db.execute("""select code, close::double as price from daily_bars
                            where date=? and tradestatus""",[day]).df().set_index('code').price
    frame['close'] = frame.code.map(quotes)
    frame.insert(0, 'day', day)
    frame['kind'], frame['model'], frame['trained_through'] = kind, model, cutoff
    frame['recorded_at'] = datetime.now(CN).isoformat(timespec='seconds')
    frame['signal'] = frame.code.map(signals) if signals is not None else '仅观察'
    check(frame, day, kind)
    save_once(dest,frame)
    check(pd.read_csv(dest),day,kind)
    return dest


def save_once(dest,frame):
    """同一交易日只发布首次完整结果，避免覆盖已做出的判断。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        temp = tmp.name
    try:
        frame.to_csv(temp,index=False,encoding='utf-8-sig')
        try:
            os.link(temp,dest)
        except FileExistsError:
            pass
    finally:
        os.unlink(temp)
    return dest


def read_records(asof, root=ROOT):
    inventories = []
    for kind in ('records','replay'):
        for file in sorted((root/kind).glob('????-??-??.csv')):
            if file.stem<=asof:
                frame = pd.read_csv(file)
                check(frame,file.stem,kind)
                inventories.append(frame)
    if not inventories:
        raise ValueError('还没有可验证的 TOP10，请先执行 daily.py')
    return pd.concat(inventories,ignore_index=True)


def history(records, asof):
    """只读取已提交整日的行情。日历缺失时中止，避免把缺行情误算成休市。"""
    with duckdb.connect(str(DB),read_only=True) as db:
        first = min(records.day.min(), str(db.execute(
            'select min(day) from (select day from trade_calendar where trading and day<=? order by day desc limit 4)',
            [asof]).fetchone()[0]))
        dates = db.execute("""select c.day, c.trading, s.records
            from trade_calendar c left join snapshots s on c.day=s.day and s.kind='bars'
            where c.day between ? and ? order by c.day""",[first,asof]).df()
        if len(dates)!=len(pd.date_range(first,asof)):
            raise ValueError('交易日历不完整，请先联网补齐')
        active = dates[dates.trading]
        days = active.day.dt.strftime('%Y-%m-%d').tolist()
        if not days or days[-1]!=asof or not set(records.day).issubset(days):
            raise ValueError('名单日期与交易日历不匹配')
        counts = db.execute("""select date, count(*) n from daily_bars where date between ? and ?
                              group by date""",[first,asof]).df().set_index('date').n
        complete = active.records.eq(active.day.map(counts)).fillna(False)
        if not complete.all():
            raise ValueError('行情快照缺失，需补齐 '+str(active.loc[~complete,'day'].dt.date.tolist()[:5]))
        rows = db.execute("""select date,code,open::double o,close::double c,preclose::double p,low::double l,
                            tradestatus active,isST st from daily_bars where date between ? and ?
                            and code in (select unnest(?))""",[first,asof,records.code.unique().tolist()]).df()
    return days, {(str(r.date.date()),r.code):r for r in rows.itertuples()}


def reject(day,code,b,buy):
    bar = SimpleNamespace(day=date.fromisoformat(day),code=code,trading=bool(b.active),
        preclose=Decimal(str(round(b.p,2))),open_raw=Decimal(str(round(b.o,2))),st=bool(b.st))
    return open_rejection(bar,1 if buy else -1)


def measure(r, later, bars):
    """今日和累计涨跌是观察值。另按 T+1 开盘模拟买入，完全卖出才评价预测。"""
    out = dict(age=len(later),today=np.nan,cumulative=np.nan,entry=None,open_to_close=np.nan,
               d1=np.nan,d2=np.nan,d3=np.nan,low=np.nan,dd=np.nan,status='待下一交易日',trigger=None,
               exit=None,net=np.nan,error_pp=np.nan)
    if not later:
        return out
    multiple, position, peak = 1., None, 1.
    for age, day in enumerate(later,1):
        b = bars.get((day,r.code))
        if b is None or pd.isna(b.active) or (b.active and
                (pd.isna(b.st) or not all(np.isfinite(v) and v>0 for v in (b.o,b.c,b.p,b.l)))):
            if out['status'] not in ('已退出','未买入'):
                out['status']='缺行情'
            return out
        if age==1:
            if not b.active or reject(day,r.code,b,True):
                out['status']='未买入'
            else:
                out.update(entry=day,status='观察中',low=0.,dd=0.)
                position=1.
        if not b.active:
            # 停牌当天仍计入持有期。若到期，复牌首个允许卖出的开盘即执行。
            if position is not None and not out['trigger']:
                trigger = reason(age,position-1)
                if trigger:
                    out.update(trigger=trigger,status='待卖出')
            continue
        multiple *= b.c/b.p
        if age<=3:
            out[f'd{age}']=multiple-1
        if day==later[-1]:
            out['today']=b.c/b.p-1
        if position is None:
            continue
        if out['trigger'] and not reject(day,r.code,b,False):
            gross = position*(b.o/b.p)
            out['low'] = min(out['low'],gross-1)
            out['dd'] = min(out['dd'],gross/peak-1)
            net = gross*(1-COST/2)/(1+COST/2)-1
            out.update(exit=day,status='已退出',net=net,
                       error_pp=(np.clip(net,-.2,.2)-r.clipped_net_estimate)*100)
            position=None
            continue
        ref = b.o if age==1 else b.p
        out['low'] = min(out['low'],position*b.l/ref-1)
        position *= b.c/ref
        peak=max(peak,position)
        out['dd']=min(out['dd'],position/peak-1)
        if not out['trigger']:
            trigger = reason(age,position-1)
            if trigger:
                out.update(trigger=trigger,status='待卖出')
    last = bars[later[-1],r.code]
    if last.active:
        out['cumulative']=multiple-1
        if out['entry']:
            out['open_to_close']=multiple*bars[later[0],r.code].p/bars[later[0],r.code].o-1
    return out


def evaluate(records, days, bars):
    """按信号日及股票分别核算，重复上榜保留多次。只汇总无待定结果的完整批次。"""
    idx = {day:i for i,day in enumerate(days)}
    current = records[(records.day==days[-1]) & (records.kind=='records')].set_index('code')['rank']
    details, groups = [], []
    for (day,kind),block in records.groupby(['day','kind'],sort=False):
        later = days[idx[day]+1:]
        rows = []
        for r in block.itertuples(index=False):
            rows.append(dict(**r._asdict(), asof=days[-1], latest_rank=current.get(r.code),
                             **measure(r,later,bars)))
        f = pd.DataFrame(rows)
        details.append(f)
        closed = f[f.status=='已退出']
        complete = f.status.isin(['已退出','未买入']).all() and len(closed)>0
        groups.append(dict(day=day,kind=kind,age=len(later),asof=days[-1],
            quoted=f.today.count(),up=int((f.today>0).sum()),today=f.today.mean(),
            cumulative=f.cumulative.mean(),open_to_close=f.open_to_close.mean(),
            d1=f.d1.mean(),d2=f.d2.mean(),d3=f.d3.mean(),repeat=f.latest_rank.count() if len(current) else np.nan,
            closed=len(closed),blocked=f.status.eq('未买入').sum(),complete=complete,
            expected_win=closed.win_estimate.mean() if complete else np.nan,
            actual_win=closed.net.gt(0).mean() if complete else np.nan,
            win_error_pp=100*(closed.net.gt(0).mean()-closed.win_estimate.mean()) if complete else np.nan,
            net=closed.net.mean() if complete else np.nan,
            net_error_pp=closed.error_pp.mean() if complete else np.nan))
    return (pd.concat(details,ignore_index=True).sort_values(['day','rank'],ascending=[False,True]),
            pd.DataFrame(groups).sort_values('day',ascending=False))
