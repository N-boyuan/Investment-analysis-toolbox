"""标准双响炮。第二炮收盘确认后给出买入信号，交给引擎在下一交易日开盘尝试成交。"""
from strategies.short_term._cannon import confirmed_signal, limit_up

NAME = "标准双响炮 · 第二炮确认"
MIN_DAYS = 20  # 最长形态含均量预热为 12 日，MA20 要求 20 日。


def decide(bars, held_days):
    return confirmed_signal(bars, held_days, limit_up, "收阳封板")
