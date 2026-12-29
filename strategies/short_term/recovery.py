"""炸板修复与断板反包。只看次日收盘确认，不推断盘中开板次数。"""
from src.backtests.strategy import Signal
from src.features.limits import limits, sealed

NAME = "炸板修复与断板反包"
MIN_DAYS = 9  # 最多回看四日的封板状态，之前保留五日。


def decide(bars, held_days):
    first, second, prev, today = bars[-4:]
    if held_days:
        if today.close_raw < today.preclose:
            return Signal("sell", "修复后收盘转跌")
        if held_days >= 2:
            return Signal("sell", "已持有两个交易日")
        return Signal("hold", "修复延续，仍在观察期内")
    failed = prev.high == limits(prev)[1] and not sealed(prev)
    broken = sealed(first) and sealed(second) and not sealed(prev) and prev.close_raw < prev.open_raw
    if not (failed or broken):
        return Signal("hold", "昨日没有触板未封或连续封板后断板收阴")
    if (today.close_raw > max(prev.high, today.open_raw)
            and today.volume >= prev.volume):
        return Signal("buy", "收阳放量突破昨日高点，" + ("断板反包" if broken else "炸板修复"))
    return Signal("hold", "尚未收阳突破昨日高点或成交量不足")
