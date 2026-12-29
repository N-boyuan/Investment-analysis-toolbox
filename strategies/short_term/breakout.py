"""平台突破与量价确认。突破基准不包含当日，防止窗口错位。"""
from src.backtests.strategy import Signal

NAME = "二十日放量突破"
MIN_DAYS = 21


def decide(bars, held_days):
    today = bars[-1]
    if held_days:
        if today.close_raw * 5 < sum(b.close_raw for b in bars[-5:]):
            return Signal("sell", "收盘跌破五日均线")
        if held_days >= 5:
            return Signal("sell", "已持有五个交易日")
        return Signal("hold", "守住五日均线且持有不足五日")
    if today.close_raw <= max(b.high for b in bars[:-1]) or today.close_raw <= today.open_raw:
        return Signal("hold", "未收阳突破前二十日最高价")
    if 10 * today.volume < 3 * sum(b.volume for b in bars[-6:-1]):
        return Signal("hold", "成交量不足前五日均量的 1.5 倍")
    return Signal("buy", "收阳突破前二十日最高价，量达前五日均量的 1.5 倍")
