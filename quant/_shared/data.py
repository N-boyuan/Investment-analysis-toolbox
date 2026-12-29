"""把 src 的行情整理为同日股票截面。日期、价格和交易资格均由此处统一生成。"""
import argparse
from contextlib import ExitStack
from datetime import date
from pathlib import Path
import json
import sys
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.storage import CACHE_ROOT, DB_DIR, WORKSPACE
from src.data.model_history import download, membership, prepare_history, digest, SW_FILES, REV

HOME = WORKSPACE / 'quant'
CACHE = CACHE_ROOT / 'quant'
CUT = '2025-12-30'
DB = DB_DIR / 'market.duckdb'
LENGTH = 16
HOLD = 5
FEATURES = ['日收益','开盘缺口','实体','振幅','上影','下影','量比','成交额','换手','五日收益','二十日收益','二十日波动']


def rolling(x, n):
    acc = np.cumsum(np.nan_to_num(x), axis=0, dtype=np.float64)
    acc[n:] -= acc[:-n]
    acc[:n-1] = 0
    return acc.astype('f')


def load_prices(source, end):
    with duckdb.connect(str(DB), read_only=True) as db:
        end = db.execute("select max(day) from snapshots where kind='bars' and day<=?", [end]).fetchone()[0]
        if not end:
            raise ValueError('没有完整日线，请用 --refresh')
        metadata = prepare_history(db, source, date(2023, 10, 1), end)
        db.fetchall()  # DuckDB 2 的显式游标完成后再创建关系
        dates = np.array([str(r[0]) for r in db.sql('select day from calendar order by day').fetchall()])
        if dates[0] > '2023-11' or dates[-1] != str(end):
            raise ValueError('本地交易日历覆盖不足')
        codes = np.array([r[0] for r in db.sql('select distinct code from prices order by code').fetchall()])
        names = dict(db.execute("""select code, name from stock_names where day=
            (select max(day) from snapshots where kind='universe' and day<=?)""", [end]).fetchall())
        bars = np.full((9,len(dates),len(codes)), np.nan, 'f')
        result = db.execute("""select date,code,o,h,l,c,p,v,a,tr,st from prices
            where active and least(o,h,l,c,p,v)>0 and p is not null and a>0""")
        while rows := result.fetchmany(50000):
            df = pd.DataFrame(rows)
            ii = np.searchsorted(dates, df[0].astype(str).to_numpy(str))
            jj = np.searchsorted(codes, df[1].to_numpy(str))
            bars[:,ii,jj] = df.iloc[:,2:].to_numpy('f').T
    return dates, codes, np.array([names.get(s) or '' for s in codes]), bars, metadata


def quote_flags(o, p, st, codes):
    # 与 src.features.limits 的 10%/20% 和分位四舍五入一致。风险警示股不新买。
    wide = np.char.startswith(codes, 'sh.68') | np.char.startswith(codes, 'sz.30')
    rate = np.where(wide, 20, np.where(st==1, 5, 10))
    base = np.rint(p*100)
    delta = np.maximum(100, base*rate)
    tick = np.rint(o*100)
    return ((tick < (base*100+delta+50)//100) & (st==0),
            tick > (base*100-delta+50)//100)


def industry_ids(source, days, symbols):
    df = pd.DataFrame(dict(date=pd.to_datetime(np.repeat(days, symbols.shape[1])),code=symbols.ravel()))
    sw = membership(source)
    sw['effective'] = sw.effective.astype(df.date.dtype)
    rows = pd.merge_asof(df, sw, by='code', left_on='date', right_on='effective', direction='backward')
    group, _ = pd.factorize(rows.industry)
    return group.astype('i').reshape(symbols.shape), rows.sector.fillna('').to_numpy(str).reshape(symbols.shape)


def features(source, dates, codes, bars, t, n, *, include_market_window=False):
    o,h,l,c,p,v,a,tr,st = bars
    ok = (st==0) & np.isfinite(tr) & (p>0)
    ret = np.where(ok, c/p-1, np.nan)
    logret = np.log1p(ret)
    # 每天独立确定股票池。向前看 20 日算因子，再取连续 16 日作为模型输入。
    liquid = np.where(rolling(ok, LENGTH+19)==LENGTH+19, rolling(a,20), -np.inf)
    if n is None:
        n = int(np.isfinite(liquid[-1]).sum())
    if n < 10 or (np.isfinite(liquid[t]).sum(1)<n).any():
        raise ValueError('股票池过小或超过最少可选数量')
    j = np.argsort(-liquid[t], axis=1, kind='stable')[:,:n]
    i = t[:,None,None] - np.arange(LENGTH)[::-1]
    pos = (i, j[:,:,None])
    r20 = rolling(logret,20)
    std = np.sqrt(np.maximum(rolling(ret**2,20)/20-(rolling(ret,20)/20)**2,0))
    feats = [ret, o/p-1, (c-o)/p, (h-l)/p, (h-np.maximum(o,c))/p, (np.minimum(o,c)-l)/p,
             np.log(v/np.maximum(rolling(v,5)/5,1)), np.log(a), np.log1p(tr),
             np.expm1(rolling(logret,5)), np.expm1(r20), std]
    x = np.stack([f[pos] for f in feats], -1)
    if not np.isfinite(x).all():
        raise ValueError('遇到异常输入')
    # 全市场控制变量保留绝对水平，不能做同日截面去均值。
    market = np.stack([np.nanmean(ret,1), np.nanstd(ret,1), (ret>0).sum(1)/ok.sum(1),
                       np.log(np.nansum(a,1)), np.nanmean(np.where(ok,r20,np.nan),1)], -1)
    # 当日参考前收衔接除权，每个窗口从同一价格基准开始。成交量额保留原值。
    scale = np.cumprod(c[pos]/p[pos], -1) / c[pos]
    candle = np.stack([q[pos]*scale for q in (o,h,l,c)] + [v[pos], a[pos]], -1)
    days = pd.DatetimeIndex(dates)
    stamp = np.stack([days.minute,days.hour,days.weekday,days.day,days.month], -1)[i[:,0]]
    group, sectors = industry_ids(source, dates[t], codes[j])
    result = dict(cols=j.astype('i'), x=x, market=market[t].astype('f'), candle=candle,
                  stamp=stamp, group=group, sectors=sectors)
    if include_market_window:
        # 日评分需要最近 20 日的等权收益和上涨家数占比，两列不需要额外的预热期。
        result['market_window'] = market[t[-1]-19:t[-1]+1,:3].astype('f')
    return result


def latest(n, refresh=False, end=None, source=None):
    """用最近 35 个市场交易日计算单个截面，日常打分无需重建历史训练集。"""
    source = source or CACHE/'history'
    count = LENGTH+19
    if refresh:
        end = sync(end, daily=True)
    if not all((source/f).exists() for f in SW_FILES):
        download(source)
    with duckdb.connect(str(DB), read_only=True) as db:
        rows = db.execute('''select day,records from trade_calendar
            left join (select * from snapshots where kind='bars') using(day)
            where trading and day<=(select max(day) from snapshots where kind='bars' and day<=?)
            order by day desc limit ?''',[end or date.today(),count]).fetchall()[::-1]
        if len(rows)!=count or any(not r[1] for r in rows):
            raise ValueError('最近 35 个交易日缺少完整快照，请使用 daily --refresh')
        df = db.execute('''select date,code,open::float o,high::float h,low::float l,close::float c,
                   preclose::float p,volume::float v,amount::float a,turn::float tr,isST st,tradestatus active
                   from daily_bars where date between ? and ? order by date,code''',[rows[0][0],rows[-1][0]]).df()
        if df.groupby('date').size().tolist()!=[r[1] for r in rows] or df.duplicated(['date','code']).any():
            raise ValueError('日线快照不完整或有重复')
        names = dict(db.execute('''select code,name from stock_names where day=
            (select max(day) from snapshots where kind='universe' and day<=?)''',[rows[-1][0]]).fetchall())
    dates = np.array([str(r[0]) for r in rows])
    codes = np.unique(df.code.to_numpy(str))
    bars = np.full((9,len(dates),len(codes)),np.nan,'f')
    good = df.active.astype(bool) & df[['o','h','l','c','p','v','a']].gt(0).all(axis=1)
    ii = np.searchsorted(dates,df.date[good].dt.strftime('%Y-%m-%d').to_numpy(str))
    jj = np.searchsorted(codes,df.code[good].to_numpy(str))
    bars[:,ii,jj] = df.loc[good,['o','h','l','c','p','v','a','tr','st']].to_numpy('f').T
    with np.errstate(divide='ignore',invalid='ignore'):
        data = features(source,dates,codes,bars,np.array([count-1]),n,include_market_window=True)
    data.update(days=dates[-1:],codes=codes,names=np.array([names.get(k) or '' for k in codes]))
    return data


def make_data(source, end, n):
    dates, codes, names, bars, meta = load_prices(source, end)
    t = np.flatnonzero(dates >= '2024-01-01')
    inputs = features(source,dates,codes,bars,t,n)
    j = inputs['cols']
    o,h,l,c,p,v,a,tr,st = bars
    buy,sell = quote_flags(o,p,st,codes)
    overnight = np.nan_to_num(o/p,nan=1.)
    intraday = np.nan_to_num(c/o,nan=1.)
    # T+1 开盘至 T+6 开盘，标签不能越过分界日。不可成交样本不参与 IC 和训练。
    exit_day = np.full(len(t),'',dtype=dates.dtype)
    y = np.full(j.shape,np.nan,'f')
    entry = t[:-HOLD-1,None]+1
    k = j[:-HOLD-1]
    exit_day[:-HOLD-1] = dates[entry[:,0]+HOLD]
    r = np.ones_like(k,dtype='f')
    for step in range(HOLD):
        r *= intraday[entry+step,k]*overnight[entry+step+1,k]
    y[:-HOLD-1] = np.where(buy[entry,k] & sell[entry+HOLD,k], r-1, np.nan)
    train = (exit_day!='') & (exit_day<CUT)
    test = (dates[t]>CUT) & (exit_day!='')
    if not test.any() or not train.any():
        raise ValueError('分界日前后没有足够样本')
    meta.update(source_revision=REV, industry_files={s:digest(source/s) for s in SW_FILES},
                history_start=dates[0], last=dates[-1], universe=n, train_days=int(train.sum()),
                test_days=int(test.sum()), missing_industry=int((inputs['group']<0).sum()))
    print(json.dumps(meta,ensure_ascii=False), flush=True)
    start = t[0]
    return dict(days=dates[t], codes=codes, names=names, **inputs, y=y, exit_day=exit_day,
                train=train, test=test, buy=buy[start:], sell=sell[start:], overnight=overnight[start:],
                intraday=intraday[start:], raw_open=o[start:], meta=json.dumps(meta))


def path(n):
    return CACHE / f'daily-{n}.npz'


def sync(end, daily=False):
    from datetime import datetime, timedelta
    from src.data.storage import CN
    from src.data.stock_days import Quotes
    now = datetime.now(CN)
    if end is None:
        end = now.date()-timedelta(days=int(now.hour<18))
    with ExitStack() as stack:
        q = Quotes(stack, progress=print)
        kwargs = dict(days=LENGTH+19) if daily else dict(start=date(2023,10,1))
        trading, _ = q.calendar(end, 0, **kwargs)
        q.prepare_market([d for d in trading if d>=date(2025,12,5)])
        q.prepare_universe([trading[-1]])
    return trading[-1]


def prepare(n=200, source=None, end=None, refresh=False):
    source = source or CACHE/'history'
    if refresh:
        end = sync(end)
    download(source)
    CACHE.mkdir(exist_ok=True, parents=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        data = make_data(source, end or date.today(), n)
    tmp = path(n).with_suffix('.tmp.npz')
    np.savez(tmp, **data)
    tmp.replace(path(n))
    print(path(n))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--end',type=date.fromisoformat)
    parser.add_argument('--universe',dest='n',type=int,default=200)
    parser.add_argument('--refresh',action='store_true')
    prepare(**vars(parser.parse_args()))
