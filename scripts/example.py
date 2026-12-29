"""功能：用同一段合成行情演示如何调用回测引擎，比较趋势策略与买入持有。

用法：在项目根目录运行 python -m src.user.example，无需联网。
自定义策略只需接收 Context，返回 Decision，再调用 show(你的策略函数)。
输出：逐日成交、现金、仓位、账户权益、下一日订单和区间盈亏。
按收盘信号在次日开盘尝试成交，忽略费用、公司行为和交易限制。
"""
from datetime import date
from decimal import Decimal as D

from src.backtests.engine import run
from src.contracts import Context, Daily, Decision, Policy


def trend(ctx: Context) -> Decision:
    """今天比昨天涨就把目标设为 50%，否则清仓。第一天不做决定。"""
    if len(ctx.closes) < 2:
        return Decision("skip", None, "warmup")
    if ctx.closes[-1] > ctx.closes[-2]:
        return Decision("target", D("0.50"), "up_day")
    return Decision("target", D("0"), "not_up")


def buy_hold(ctx: Context) -> Decision:
    """空仓尝试投入一半权益，持仓后保持原股数，不每天调回 50%。"""
    if ctx.held:
        return Decision("hold", None, "already_held")
    return Decision("target", D("0.50"), "first_entry")


def show(policy: Policy):
    """准备四日不复权开收盘价。真实应用可将 bars 换成按交易日升序的日线。"""
    bars = tuple(Daily(date(2025, 3, day), D(op), D(cl))
                 for day, op, cl in [(3, 10, 10), (4, 10, 11), (5, 12, 10), (6, 9, 9)])
    cash = D("10000")
    log = run(bars, policy, cash, lot=100)
    print(f"\n{policy.__name__}  初始资金 {cash:,.2f} 元，每手 100 股")
    print("交易日       成交股数    持股      现金        权益   次日订单  收盘信号")
    for row in log:
        print(f"{row['day']} {row['filled_qty']:+8} {row['held']:7} {row['cash']:10.2f} "
              f"{row['equity']:11.2f} {row['next_qty']:+8}  {row['reason']}")
    profit = log[-1]["equity"] - cash
    print(f"区间盈亏 {profit:+,.2f} 元，收益率 {profit / cash:+.2%}")
    return log


if __name__ == "__main__":
    show(trend)
    show(buy_hold)
