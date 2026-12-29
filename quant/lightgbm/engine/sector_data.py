"""全市场样本及行业因子。训练、评分使用相同的横截面函数。"""
import json
from datetime import timedelta
import duckdb
import numpy as np
import pandas as pd

from engine.dataset import ROOT,DB,NAMES,factors,read_bars,scoring_set
from src.data.model_history import SW_FILES,HISTORY,REV,prepare_history,membership,digest
from src.data.research import price_session
from engine.reporting import save_json

OUT = ROOT/'artifacts'/'data'
SRC = OUT/'source'
FEATURES = NAMES + ['sw1_return','sw1_breadth','sw3_return','sw3_breadth','sw3_momentum5',
                    'sw3_amount_share','relative_1','relative_5','sw3_return_rank']


def add_sectors(samples, members):
    """只聚合 T 日合格股。即使退市或未来停牌，T 日仍参与板块统计与入选。"""
    x = samples.sort_values(['date','code']).reset_index(drop=True)
    x['date'] = x.date.astype('datetime64[us]')
    x = pd.merge_asof(x,members,by='code',left_on='date',right_on='effective',direction='backward')
    x['sw1'] = x.industry.str[:2]
    x['amount'] = np.expm1(x.log_amount.astype(float))
    x['up'] = x.return1.gt(0).astype(float)
    for col,group in [('sw1','sw1'),('sw3','industry')]:
        g = x.groupby(['date',group],sort=False)
        x[col+'_return'] = g.return1.transform('mean')
        x[col+'_breadth'] = g.up.transform('mean')
    x['sw3_momentum5'] = g.momentum_5.transform('mean')
    x['sw3_amount_share'] = g.amount.transform('sum')/x.groupby('date').amount.transform('sum')
    x['relative_1'] = x.return1-x.sw3_return
    x['relative_5'] = x.momentum_5-x.sw3_momentum5
    x['sw3_return_rank'] = g.return1.rank(pct=True)
    if x.groupby('date').industry.count().div(x.groupby('date').size()).min()<0.95:
        raise ValueError('申万三级当日覆盖率低于95%')
    for name in FEATURES[len(NAMES):]:
        x[name]=x[name].astype('float32')
    return x.drop(columns=['up','amount','sw1'])


def block(df, members):
    """先确定每个信号日候选和特征。未来不可观测的标签保持缺失，不替换入选者。"""
    x,eligible,_,opens,valid = factors(df)
    realized = (opens.shift(-6)/opens.shift(-1)-1).where(valid.rolling(6).sum().shift(-6).eq(6))
    mask=eligible.to_numpy().copy()
    mask[-6:]=False
    i,j=np.nonzero(mask)
    samples=pd.DataFrame(dict(date=eligible.index[i],exit_date=eligible.index[i+6],
                              code=eligible.columns[j],ret5=realized.to_numpy()[mask]))
    for name,f in zip(NAMES,x,strict=True):
        samples[name]=f.to_numpy()[mask].astype('float32')
    return add_sectors(samples,members)


def build(end,online=False):
    if online:
        with price_session() as q:
            last=q.calendar(min(end,q.end),0,days=1)[0][-1]
            q.prepare_market([last])
            q.prepare_universe([last])
    members=membership(SRC)
    with duckdb.connect(str(DB),read_only=True) as db:
        last=db.execute("select max(day) from snapshots where kind='bars' and day<=?",[end]).fetchone()[0]
        start=(pd.Timestamp(last)-pd.DateOffset(years=3)).date()+timedelta(days=1)
    if online:
        with price_session() as q:
            days,_=q.calendar(last,20,start=start)
            # 历史包截止后只补增量，不重新请求三年历史。
            cutoff=duckdb.read_parquet(str(SRC/'daily.parquet')).aggregate('max(date)').fetchone()[0]
            q.prepare_market([d for d in days if d>pd.Timestamp(cutoff).date()] or [last])
    with duckdb.connect(str(DB),read_only=True) as db:
        first=db.execute("select day from trade_calendar where trading and day<? order by day desc limit 1 offset 19",[start]).fetchone()
        if not first:
            raise ValueError('三年交易日历不足，请先补齐交易日历')
        first=first[0]
        audit=prepare_history(db,SRC,first,last)
        days=[r[0] for r in db.execute('select day from calendar order by day').fetchall()]
        if days[-1]!=last or len(days)<700 or (db.execute('select count(*) from trade_calendar where day between ? and ?',
                [first,last]).fetchone()[0]!=(last-first).days+1):
            raise ValueError('三年交易日历不连续')
        print('行情天数',len(days),audit,flush=True)
        # 每批带前20日预热和后6日标签期，限制16GB电脑内存占用。
        folder=OUT/'datasets'
        folder.mkdir(parents=True,exist_ok=True)
        for begin in range(20,len(days)-6,80):
            stop=min(begin+80,len(days)-6)
            df=db.execute('from prices where date between ? and ? order by date,code',
                          [days[begin-20],days[stop+5]]).df()
            batch=block(df,members)
            if batch.date.nunique()!=stop-begin:
                raise ValueError('因子窗口缺少交易日')
            db.register('batch_rows',batch)
            db.execute(('create temp table samples as ' if begin==20 else 'insert into samples ')+
                       'select * from batch_rows')
            db.unregister('batch_rows')
            print('已计算',days[stop-1],len(batch),flush=True)
        rows,missing,unknown=db.execute('select count(*),count(*)-count(ret5),count(*)-count(industry) from samples').fetchall()[0]
        tmp=folder/'training.tmp.parquet'
        db.table('samples').write_parquet(str(tmp),compression='zstd')
    sha=digest(tmp)
    path=folder/f'{last}-{sha[:12]}.parquet'
    tmp.replace(path)
    info=dict(file=path.name,sha256=sha,asof=last,first=days[20],last_signal=days[-7],warmup_from=first,
              days=len(days)-20,signal_days=len(days)-26,rows=rows,missing_returns=missing,unmapped=unknown,
              features=FEATURES,source_revision=REV,inputs={**HISTORY,**{f:digest(SRC/f) for f in SW_FILES}},audit=audit)
    save_json(OUT/'dataset.json',info)
    print('训练集',rows,'缺少标签',missing,'未映射行业',unknown,flush=True)


def today_pool(end):
    df,names=read_bars(end,21)
    day=df.date.max()
    pool=scoring_set(df,names)
    valid=pool.loc[pool.reason.eq(''),['code',*NAMES]].copy()
    valid['date']=day
    scored=add_sectors(valid,membership(SRC))
    return str(day.date()),pool[['code','name','reason']].merge(scored,on='code',how='left',validate='1:1')



def source_info():
    return json.loads((OUT/'dataset.json').read_text(encoding='utf8'))


def load(info):
    path=OUT/'datasets'/info['file']
    if digest(path)!=info['sha256'] or info['features']!=FEATURES:
        raise ValueError('样本或因子版本不匹配，请重新构建')
    with duckdb.connect() as db:
        db.execute("set threads=3")
        db.execute("set memory_limit='700MB'")
        db.execute("set enable_progress_bar=false")
        # 日期内按代码稳定排序，在前50边界并列时只使用代码打破平局。
        data=db.execute('select date,exit_date,ret5,'+','.join(FEATURES)+
                        ' from read_parquet(?) order by date,code',[str(path)]).fetchnumpy()
    dates,exits,y=(np.asarray(np.ma.filled(data.pop(k),np.nan)) if k=='ret5'
                   else data.pop(k) for k in ('date','exit_date','ret5'))
    # 少数股票尚无申万映射。明确保留历史加载时的零填充，避免依赖掩码数组底层值。
    matrix=np.column_stack([np.ma.filled(data.pop(f),0.) for f in FEATURES])
    return matrix,dates,exits,y
