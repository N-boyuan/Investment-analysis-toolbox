"""前炮后潜伏。仅在第 3 个整理日收盘选出，成交后等待原前炮对应的第二炮。"""
from src.backtests.strategy import Signal
from strategies.short_term._cannon import after_second, bullish, consolidating, first_shot, second_shot

NAME = "标准双响炮 · 第一炮后整理三日"
MIN_DAYS = 20


def decide(bars, held_days):
    if not held_days:
        first = bars[-4]
        if not first_shot(bars, len(bars)-4):
            return Signal("hold", "三个交易日前没有放量收阳封板")
        if not consolidating(first, bars[-3:]):
            return Signal("hold", "未满足连续三日缩量整理条件")
        if not bullish(bars):
            return Signal("hold", "未满足 MA5 > MA10 > MA20")
        return Signal("buy", f"第一炮 {first.day}，缩量整理 3 日，守住开盘价且均线多头排列")

    if held_days >= 8:
        return Signal("sell", "已持有 8 个交易日")
    traded = [b for b in bars if b.trading]
    buy_index = len(traded) - held_days
    first_index = buy_index - 4  # 第一炮、3 个整理日、买入日
    if first_index < 0:
        return Signal("hold", "停牌后窗口不足，无法定位第一炮")
    first = traded[first_index]
    # 持仓第 1～3 日分别对应整理 3～5 日。重新定位最早的后炮，无需保存跨股票状态。
    # 必须先确认后炮，确认当天的放量和大阳线不能再触发潜伏期卖出。
    for i in range(buy_index, min(buy_index + 3, len(traded))):
        if second_shot(first, traded[first_index+1:i], traded[i]):
            return after_second(traded, i)

    today = traded[-1]
    if today.low < first.open_raw:
        return Signal("sell", "最低价跌破第一炮开盘价")
    if 5 * today.volume > 4 * first.volume:
        return Signal("sell", "未确认第二炮，成交量超过第一炮的 80%")
    if 20 * abs(today.close_raw - today.open_raw) > today.close_raw:
        return Signal("sell", "未确认第二炮，单日实体超过收盘价的 5%")
    if held_days > 2:
        return Signal("sell", "持仓超过 2 个交易日仍未确认第二炮")
    return Signal("hold", "仍在等待第二炮")
