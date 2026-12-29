"""收盘封板接力。首板、二板合并观察，跳过高位连板和一字板。"""
from src.backtests.strategy import Signal
from src.features.limits import sealed

NAME = "首板与二板放量接力"
MIN_DAYS = 8  # 最近三日辨别板数，前面保留五个交易日，避开新股初期。


def decide(bars, held_days):
    if held_days:
        return Signal("sell", "买入日收盘发出退出信号，下一交易日开盘尝试卖出")
    before, prev, today = bars[-3:]
    if not sealed(today) or today.low == today.high:
        return Signal("hold", "未收在估算涨停价或为一字板")
    if sealed(prev) and sealed(before):
        return Signal("hold", "已连续三板或以上")
    if 5 * today.volume < sum(b.volume for b in bars[-6:-1]):
        return Signal("hold", "成交量低于前五日均量")
    level = "二板" if sealed(prev) else "首板"
    return Signal("buy", f"{level}收盘封住，非一字且成交量不低于前五日均量")
