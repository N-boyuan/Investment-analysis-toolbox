"""从共享 DuckDB 读取已提交的全市场交易日。构建因子时不访问未来价格。"""
from contextlib import ExitStack
from pathlib import Path
import sys
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# ROOT 只定位本工具的权重和训练文件。共享 src 与 workspace 位于投资分析根目录。
PROJECT_ROOT = ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.data.storage import DB_DIR, atomic
from src.data.stock_days import Quotes

DB = DB_DIR / "market.duckdb"
NAMES = ["return1","gap","body","range","upper","lower","turn","log_amount"]
NAMES += [f"{key}_{n}" for n in (3,5,10,20) for key in ("momentum","volatility","volume_ratio","bias")]


def refresh(end, count):
    """仅显式要求时联网，复用原项目的日历、整日校验及增量抓取。"""
    with ExitStack() as stack:
        q = Quotes(stack, progress=print)
        days, _ = q.calendar(end, 0, days=count)
        q.prepare_market(days)
        q.prepare_universe([days[-1]])
        return days[-1]


def read_bars(end, count):
    if not DB.exists():
        raise ValueError("缺少共享数据库，请用 --refresh 联网补齐")
    with duckdb.connect(str(DB), read_only=True) as db:
        days = db.execute("""select day,records from snapshots where kind='bars' and day<=?
                              order by day desc limit ?""",[end,count]).fetchall()[::-1]
        if len(days)<count:
            raise ValueError(f"需要 {count} 个整日快照，当前只有 {len(days)}")
        first, last = days[0][0],days[-1][0]
        missing = db.execute("""select day from trade_calendar where trading and day between ? and ?
                       except select day from snapshots where kind='bars'""",[first,last]).fetchall()
        if missing:
            raise ValueError(f"缺少交易日 {missing[:3]}，请用 --refresh")
        df = db.execute("""select date,code,open::double o,high::double h,low::double l,
              close::double c,preclose::double p,volume::double v,amount::double a,
              turn::double tr,tradestatus as active,isST as st from daily_bars
              where date between ? and ? and date in (select day from snapshots where kind='bars')
              order by date,code""",[first,last]).df()
        if df.groupby('date').size().tolist()!=[n for _,n in days]:
            raise ValueError("日线记录数与完整快照不一致")
        names = db.execute("""select code,name,trading from stock_names where day=?
            and exists(select 1 from snapshots where day=? and kind='universe')""",[last,last]).df()
    return df,names


def factors(df):
    """每个窗口按市场交易日对齐。使用当日参考前收衔接跨除权日的收益。"""
    w = df.set_index(["date","code"]).unstack()
    o,h,l,c,p,v,a,tr = [w[k] for k in ("o","h","l","c","p","v","a","tr")]
    trading = w.active.eq(True) & v.gt(0)
    prices = (o>0)&(c>0)&(l>0)&(h>0)&(p>0)
    good = trading & prices & w.st.eq(False)
    eligible = good.rolling(21).sum().eq(21) & a.ge(0) & tr.notna()
    ratio = c / p.where(p>0)
    idx = ratio.where(trading & prices).cumprod()
    x = [ratio-1,o/p-1,(c-o)/p,(h-l)/p,(h-np.maximum(o,c))/p,
         (np.minimum(o,c)-l)/p,tr,np.log1p(a)]
    for n in (3,5,10,20):
        x.extend([idx/idx.shift(n)-1,(ratio-1).rolling(n).std(),
                  v/v.rolling(n).mean(),idx/idx.rolling(n).mean()-1])
    for f in x:
        eligible &= np.isfinite(f)
    reason = np.select([w.active.iloc[-1].isna(),~trading.iloc[-1],w.st.iloc[-1].eq(True),
                        ~prices.iloc[-1],~good.rolling(21).sum().iloc[-1].eq(21),~eligible.iloc[-1]],
                       ["缺少日线","停牌或零成交","风险警示","价格无效","近21日不足或含异常交易日","因子缺失"],default="")
    return x,eligible,reason,idx*o/c,trading & prices


def scoring_set(df,names):
    x,eligible,reason,_,_ = factors(df)
    day = df.date.max()
    today = df[df.date==day].set_index("code")
    if names.empty or not names.code.is_unique:
        raise ValueError("缺少当日完整名单，请加 --refresh 更新")
    pool = names.set_index("code").sort_index()
    common = pool.index.intersection(today.index)
    if len(common)<0.99*len(pool) or (pool.loc[common,"trading"]!=today.loc[common,"active"]).any():
        raise ValueError("名单与行情覆盖或交易状态不一致")
    pool["reason"] = pd.Series(reason,index=eligible.columns).reindex(pool.index).fillna("缺少日线")
    for name,f in zip(NAMES,x,strict=True):
        pool[name] = f.iloc[-1].astype("float32")
    return pool.reset_index()
