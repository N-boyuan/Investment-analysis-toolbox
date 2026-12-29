"""研究脚本的行情入口。负责会话、缺失行情补取和查询，评分与展示由调用方实现。"""
from collections import namedtuple
from contextlib import contextmanager, ExitStack, redirect_stdout
from datetime import datetime, timedelta
import sys
import duckdb

from src.contracts import StockDay
from .stock_days import Quotes
from .storage import CN, MARKET


def completed_day():
    """保守按北京时间盘后取数，节假日交给交易日历处理。"""
    now = datetime.now(CN)
    day = now.date() - timedelta(days=int(now.hour < 17))
    while day.weekday() > 4:
        day -= timedelta(days=1)
    return day


@contextmanager
def price_session(*, offline=False, root=MARKET):
    stack = ExitStack()
    try:
        data = Quotes(stack, root, offline=offline)
        data.end = completed_day()
        yield data
    except duckdb.Error as exc:
        raise RuntimeError(f"行情库访问失败，请检查数据库占用。{exc}") from exc
    finally:
        # SDK 登出会输出文字，不能混进分析脚本的 JSON。
        with redirect_stdout(sys.stderr):
            stack.close()


@contextmanager
def market_session(day=None, *, offline=False, root=MARKET, count=120):
    """在线按交易日历补齐所需窗口，离线保留原有最近可用窗口行为。"""
    with price_session(offline=offline, root=root) as data:
        if not offline:
            end = min(day or data.end, data.end)
            # 日历可能比整日快照晚入库。快照证明当日开市，连续性由日历核对。
            sessions = dict(data.store.calendar(end - timedelta(days=count * 2 + 30), end))
            known = data.store.snapshots("bars", end - timedelta(days=count * 2 + 30), end)
            sessions.update(dict.fromkeys(known, True))
            days = sorted(d for d in sessions if sessions[d])[-count:]
            with redirect_stdout(sys.stderr):
                if len(days) < count or sum(d >= days[0] for d in sessions) != (end-days[0]).days+1:
                    days, _ = data.calendar(end, 0, days=count)
                data.prepare_market(days)
                data.market_names(days[-1])
            data.end = days[-1]
        yield data


def last_price(data, code, day):
    """查询截至观察日最近有成交的收盘及滚动估值。停牌时分批向前找。"""
    db = data.store.db
    day = min(day, data.end)
    # 指定日期已有成交则无需再访问日历或外部行情。
    cached = db.execute("""SELECT date, close, peTTM FROM daily_bars
        WHERE code=? AND date=? AND tradestatus AND volume>0""", [code, day]).fetchone()
    if cached:
        return cached
    if not data.offline:
        end = day
        with redirect_stdout(sys.stderr):
            while end.year >= 1991:
                days, _ = data.calendar(end, 0, days=20)
                bars = data.single(days, code)
                if any(b and b.trading and b.volume for b in bars):
                    break
                if not any(bars):
                    raise ValueError(f"{code} 截至 {end} 没有可核验的个股行情")
                end = days[0] - timedelta(days=1)
    row = db.execute("""
        SELECT date, close, peTTM FROM daily_bars
        WHERE code=? AND date<=? AND tradestatus AND volume>0
        ORDER BY date DESC LIMIT 1""", [code, day]).fetchone()
    return row


def trading_rows(data, days):
    """返回交易日、股票代码、涨跌幅、成交额和成交量。"""
    return data.store.db.execute("""SELECT date, code, pctChg::DOUBLE, amount::DOUBLE, volume
        FROM daily_bars WHERE date BETWEEN ? AND ? AND tradestatus AND volume>0
        AND pctChg IS NOT NULL""", [days[0],days[-1]]).fetchall()


MarketDay = namedtuple("MarketDay", "day count amount change volume traded rising")


def market_window(data, day):
    """扫描与单板块共用同一套交易日、完整性检查和等权基准。"""
    db = data.store.db
    dates = db.execute("""SELECT day,records FROM snapshots WHERE kind='bars' AND day<=?
                          ORDER BY day DESC LIMIT 120""", [min(day or data.end, data.end)]).fetchall()[::-1]
    days = [d for d,n in dates]
    if len(days)<31:
        raise ValueError("至少需要连续 31 个完整市场交易日，建议 120 日")
    # 排除只有个股补数的日期，防止漏日后误算连续涨停和收益。
    totals = db.execute("""SELECT date, count(*),
        sum(amount) FILTER (WHERE tradestatus AND volume>0),
        avg(pctChg) FILTER (WHERE tradestatus AND volume>0),
        sum(volume) FILTER (WHERE tradestatus AND volume>0 AND pctChg IS NOT NULL),
        count(*) FILTER (WHERE tradestatus AND volume>0 AND pctChg IS NOT NULL),
        count(*) FILTER (WHERE tradestatus AND volume>0 AND pctChg>0)
        FROM daily_bars WHERE date BETWEEN ? AND ? GROUP BY date ORDER BY date""",
        [days[0],days[-1]]).fetchall()
    totals = [MarketDay(*row) for row in totals]
    calendar = db.execute("SELECT day FROM trade_calendar WHERE trading AND day BETWEEN ? AND ?",
                          [days[0],days[-1]]).fetchall()
    if [(r.day,r.count) for r in totals]!=dates or any(d not in days for d, in calendar):
        raise ValueError("全市场日线缺日或数量不符，请先补齐缓存")
    market = [float(row.change) for row in totals]
    return days, totals, market


def read_stocks(data, days, codes):
    db = data.store.db
    by_day = {d:{} for d in days}
    for row in db.execute("""SELECT * FROM daily_bars WHERE date BETWEEN ? AND ?
        AND code IN (SELECT unnest(?)) AND tradestatus AND volume>0 AND pctChg IS NOT NULL""",
        [days[0],days[-1],sorted(codes)]).fetchall():
        b = StockDay(*row)
        by_day[b.day][b.code] = b
    names = dict(db.execute("""SELECT code,arg_max(name,day) FROM stock_names
        WHERE day<=? AND code IN (SELECT unnest(?)) GROUP BY code""",
        [days[-1], sorted(codes)]).fetchall())
    return list(by_day.values()), names
