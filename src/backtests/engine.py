"""极简日线时钟。单标的、无费用、无公司行为，调用方可提供开盘拒单规则。
只用于验证接口与信号时序，不可据此评估真实策略收益。
"""
from datetime import date
from decimal import Decimal
from typing import Callable
from src.contracts import Context, Daily, Decision, Policy


def run(bars: tuple[Daily, ...], policy: Policy, cash: Decimal, lot: int, *,
        reject: Callable[[date, int], str | None] | None = None) -> list[dict]:
    """按日返回账户快照。lot 为每次整批股数；正数买、负数卖。

    reject 按开盘时已知信息返回拒单原因，返回 None 则继续检查资金。
    当日只处理上一日的待单，未成交就取消。收盘后由 policy 基于实际持仓
    重新决策。期末未执行意图只记录 next_qty，不以最后收盘价伪造成交。
    """
    if not bars or cash <= 0 or lot < 1 or any(b.day <= a.day for a,b in zip(bars,bars[1:])):
        raise ValueError("INVALID_INPUT")
    held, closes, log, pending = 0, [], [], None
    for b in bars:
        if b.open_raw <= 0 or b.close_raw <= 0:
            raise ValueError("BAD_PRICE")
        # 次日开盘处理昨天确定的股数。跳空超预算时整单拒绝。
        delta, status, origin = 0, "no_order", None
        if pending is not None:
            origin, qty = pending
            pending = None
            blocked = reject(b.day, qty) if reject else None
            if blocked:
                status = blocked
            elif qty * b.open_raw > cash:
                status = "insufficient_cash"
            else:
                delta, status = qty, "filled"
                cash -= delta * b.open_raw
                held += delta
        # 收盘后才调用策略。策略只见当前和历史收盘价。
        closes.append(b.close_raw)
        equity = cash + held * b.close_raw
        d = policy(Context(b.day, tuple(closes), held))
        if not isinstance(d, Decision):
            raise TypeError("INVALID_DECISION")
        if d.action == "target":
            # 下单股数以决策时已知的收盘价估算。不能用明天的开盘价倒推今天的订单。
            desired = int(equity * d.weight / (lot * b.close_raw)) * lot
            if desired != held:
                pending = (b.day, desired-held)
        log.append(dict(day=b.day, order_from=origin, status=status, filled_qty=delta,
                        cash=cash, held=held, equity=equity, decision=d.action,
                        reason=d.reason, next_qty=pending[1] if pending else 0))
    return log
