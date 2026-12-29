"""普通双响炮。两根放量大阳线之间缩量整理 1～5 日，第二炮收盘确认。

选股：python -m src.backtests run strategies/short_term/double_cannon_normal.py
回测：python -m src.backtests test strategies/short_term/double_cannon_normal.py --days 60
"""
from strategies.short_term._cannon import confirmed_signal

NAME = "普通双响炮 · 第二炮确认"
MIN_DAYS = 20  # 入场要求 MA5 > MA10 > MA20。


def large_bullish(bar):
    """相对前收涨幅严格超过 5%，同时收盘高于开盘。直接比较原价，避免涨幅四舍五入。"""
    return bar.close_raw > bar.open_raw and 100 * bar.close_raw > 105 * bar.preclose


def decide(bars, held_days):
    return confirmed_signal(bars, held_days, large_bullish, "收阳且涨幅超过 5%")
