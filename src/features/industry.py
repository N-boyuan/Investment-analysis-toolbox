"""产业研究的情景计算。数量使用同一种实物单位，所有比率输入小数，金额单位由调用方统一。"""

from math import isfinite


def _check(**fields):
    for name, value in fields.items():
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
            raise ValueError(f"{name} 需要有限数值，缺少参数时保留缺口")


def _fraction(**fields):
    _check(**fields)
    for name, value in fields.items():
        if not 0 <= value <= 1:
            raise ValueError(f"{name} 需要 0 至 1 的比例")


def effective_supply(*, capacity, active, utilization, yield_rate, qualified):
    """从满期投入产能估算目标规格可交付量，各折减系数按上一层的剩余量计算。"""
    _check(capacity=capacity)
    _fraction(active=active, utilization=utilization, yield_rate=yield_rate, qualified=qualified)
    if capacity < 0:
        raise ValueError("产能不能为负")
    return capacity * active * utilization * yield_rate * qualified


def balance(*, units, usage, penetration, supply, price):
    """同期间、同地区的供需。supply 为可用供给量，缺口为正表示需求超过供给。"""
    _check(units=units, usage=usage, supply=supply, price=price)
    _fraction(penetration=penetration)
    if min(units, usage, supply, price) < 0:
        raise ValueError("实物量与价格不能为负")
    demand = units * usage * penetration
    return dict(demand=demand, gap=demand - supply, potential_sales=demand * price)


def product(*, demand, share, deliverable, price, unit_cost):
    """按公司有效供应量限制销量。仅测算在假设当期全部交付并确认时的收入和毛利。"""
    _check(demand=demand, deliverable=deliverable, price=price, unit_cost=unit_cost)
    _fraction(share=share)
    if min(demand, deliverable, price, unit_cost) < 0:
        raise ValueError("需求、交付能力、单价和成本不能为负")
    volume = min(demand * share, deliverable)
    return dict(volume=volume, revenue=volume * price, gross_profit=volume * (price - unit_cost))


def implied_profit(*, market_cap, annual_return, years, exit_pe, base_profit):
    """假设无分红和股本变化，按退出 PE 反推归母净利润门槛。基期亏损或零利润时无 CAGR。"""
    _check(market_cap=market_cap, annual_return=annual_return, years=years,
           exit_pe=exit_pe, base_profit=base_profit)
    if min(market_cap, exit_pe, years) <= 0 or annual_return <= -1:
        raise ValueError("市值、退出 PE 和年数须为正，年化收益率须大于 -100%")
    required = market_cap * (1 + annual_return) ** years / exit_pe
    return dict(required_profit=required,
                cagr=(required / base_profit) ** (1 / years) - 1 if base_profit > 0 else None)
