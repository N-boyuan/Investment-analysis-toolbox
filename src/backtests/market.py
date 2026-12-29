"""全市场日线回放。每股独立记账，只汇集合并实际成交的交易。"""
from .replay import replay, trade_rows


def spans(data, dates, begin):
    """只裁掉两端没有记录的区间。中间缺日严禁跳过，交易状态为停牌的行保留。"""
    for code, series in data.histories(dates):
        first = next((i for i in range(begin,len(series)) if series[i] is not None), None)
        if first is None:
            continue
        stop = len(series)
        while series[stop-1] is None:
            stop -= 1
        if None in series[first:stop]:
            raise ValueError(f"{code} 在 {dates[series.index(None, first)]} 缺少日线，不能跨日成交")
        yield code, series, first, stop


def market_replay(data, strategy, dates, begin, cash, weight, lot, names):
    """逐股回放后按买入日归并。区分没有行情和有行情但未成交。"""
    trades = []
    has_data = False
    for code, bars, first, stop in spans(data, dates, begin):
        has_data = True
        size = lot or (200 if code.startswith("sh.68") else 100)
        log = replay(strategy, bars[:stop], first, cash, size, weight,
                     sessions=dates[:stop], allow_unavailable=True)
        trades.extend(trade_rows(log, names, dates[first:stop]))
    if not has_data:
        raise ValueError("指定区间内没有沪深股票记录")
    trades.sort(key=lambda t: (t["buy-date"], t["code"]))
    return trades
