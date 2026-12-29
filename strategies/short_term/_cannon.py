"""双响炮策略共用的日线条件。只看截至信号日的价格和股数，均量不含被比较日。"""
from src.backtests.strategy import Signal
from src.features.limits import sealed


def bullish(bars):
    """信号日收盘 MA5 > MA10 > MA20，统一放大到 20 日之和再比较。"""
    closes = [b.close_raw for b in bars[-20:]]
    return 4 * sum(closes[-5:]) > 2 * sum(closes[-10:]) > sum(closes)


def limit_up(bar):
    # 收阳且收盘封板，自然排除开高低收相同的一字板。
    return bar.close_raw > bar.open_raw and sealed(bar)


def first_shot(bars, index, shot=limit_up):
    """前炮成交量至少为此前五日均量的 1.5 倍，不限制前一天是否封板。"""
    first = bars[index]
    return (shot(first)
            and 10 * first.volume >= 3 * sum(b.volume for b in bars[index-5:index]))


def consolidating(first, middle):
    """整理 1～5 日。看区间均量，允许单日超过前炮量的八成。"""
    return (1 <= len(middle) <= 5
            and 5 * sum(b.volume for b in middle) <= 4 * len(middle) * first.volume
            and all(b.low >= first.open_raw and not sealed(b)
                    and 20 * abs(b.close_raw - b.open_raw) <= b.preclose for b in middle))


def second_shot(first, middle, today, shot=limit_up):
    """后炮只需收盘突破前炮收盘价，整理期间的上影线不构成额外门槛。"""
    return (shot(today) and today.close_raw > first.close_raw
            and consolidating(first, middle)
            and 2 * len(middle) * today.volume >= 3 * sum(b.volume for b in middle))


def after_second(traded, index):
    """锁定第一根合格后炮。确认当天为第 0 日，随后每个有交易的持仓日加一。"""
    today, shot = traded[-1], traded[index]
    if 2 * today.close_raw < shot.open_raw + shot.close_raw:
        return Signal("sell", "收盘跌破第二炮实体中点")
    if 5 * today.close_raw < sum(b.close_raw for b in traded[-5:]):
        return Signal("sell", "收盘跌破 MA5")
    if len(traded) - index - 1 >= 5:
        return Signal("sell", "第二炮确认后已持有 5 个交易日")
    return Signal("hold", f"第二炮已于 {shot.day} 确认，未触发退出条件")


def confirmed_signal(bars, held_days, shot, label):
    """确认型策略共用入场和退出流程。前后两炮使用同一个价格条件。"""
    if held_days:
        if held_days >= 5:
            return Signal("sell", "第二炮确认后已持有 5 个交易日")
        # 买入日为持仓第 1 日，前一交易日即后炮。持仓中途停牌不增加持仓天数。
        traded = [b for b in bars if b.trading]
        index = len(traded) - held_days - 1
        if index < 0 or len(traded) < 5:
            return Signal("hold", "停牌后窗口不足，无法定位第二炮或 MA5")
        return after_second(traded, index)

    today = bars[-1]
    if not shot(today):
        return Signal("hold", f"当日未满足{label}条件")
    if not bullish(bars):
        return Signal("hold", "未满足 MA5 > MA10 > MA20")
    for gap in range(1, 6):
        index = len(bars) - gap - 2
        first = bars[index]
        if first_shot(bars, index, shot) and second_shot(first, bars[index+1:-1], today, shot):
            return Signal("buy", f"第一炮 {first.day}，缩量整理 {gap} 日，第二炮放量突破前炮（{label}）")
    return Signal("hold", "未满足前炮、缩量整理和后炮突破条件")
