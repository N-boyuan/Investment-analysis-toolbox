"""趋势股缩量回踩与转强确认。均线按各自观察日截止计算。"""
from src.backtests.strategy import Signal

NAME = "缩量回踩后转强"
MIN_DAYS = 11


def decide(bars, held_days):
    prev, today = bars[-2:]
    if held_days:
        if today.close_raw * 5 < sum(b.close_raw for b in bars[-5:]):
            return Signal("sell", "收盘跌破五日均线")
        if held_days >= 3:
            return Signal("sell", "已持有三个交易日")
        return Signal("hold", "守住五日均线且持有不足三日")
    ma5 = sum(b.close_raw for b in bars[-6:-1]) / 5
    ma10 = sum(b.close_raw for b in bars[:-1]) / 10
    if not (ma5 > ma10 and prev.low <= ma5 and ma10 <= prev.close_raw < prev.preclose):
        return Signal("hold", "昨日未在多头均线下回踩五日线并守住十日线")
    if 25 * prev.volume > 4 * sum(b.volume for b in bars[-7:-2]):
        return Signal("hold", "昨日成交量超过此前五日均量的八成")
    if today.close_raw > max(prev.high, today.open_raw) and today.volume > prev.volume:
        return Signal("buy", "缩量回踩后放量收阳，收盘越过昨日高点")
    return Signal("hold", "尚未放量收阳突破昨日高点")
