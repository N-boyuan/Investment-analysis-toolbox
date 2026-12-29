"""把独立形态信号交给既有日线引擎。账户、仓位和绩效均在策略文件外处理。"""
from collections import Counter
from decimal import Decimal

from src.contracts import Decision
from src.features.limits import limits
from .engine import run
from .strategy import Strategy


def open_rejection(bar, qty):
    """开盘只查看交易状态、参考价、风险标记和开盘价，不查看当日高低收或总量。"""
    if not bar.trading or bar.preclose <= 0:
        return "unavailable"
    if qty > 0 and bar.st:
        return "risk_warning"
    lower, upper = limits(bar)
    if qty > 0 and bar.open_raw >= upper:
        return "limit_up"
    if qty < 0 and bar.open_raw <= lower:
        return "limit_down"
    return None


def replay(strategy: Strategy, series, begin: int, cash: Decimal, lot: int, weight: Decimal, *,
           sessions=None, allow_unavailable=False):
    """begin 前只预热。真实回测传入含预热期的交易日历，合成样例可自定义时钟。"""
    if not 0 <= begin < len(series) or not 0 < weight <= 1:
        raise ValueError("回测起点或买入仓位不合法")
    bars = series[begin:]
    if None in bars:
        raise ValueError("回测区间缺日线，请检查上市日期、退市日期或数据完整性，不能跨缺口成交")
    if sessions is not None and (len(series) != len(sessions) or any(
            bar is not None and bar.day != day for bar, day in zip(series, sessions))):
        raise ValueError("行情与交易日历不符，不能保证信号日 T+1 成交")
    indices = {b.day: i for i, b in enumerate(series) if b is not None}
    held_days = 0
    actions = []

    def policy(ctx):
        nonlocal held_days
        i = indices[ctx.day]
        held_days = held_days + int(series[i].trading) if ctx.held else 0
        window = series[max(0, i + 1 - strategy.min_days):i + 1]
        signal, reason = strategy.evaluate(window, held_days)
        actions.append(signal.action if signal else "unavailable")
        if signal is None:
            return Decision("skip", None, reason)
        if signal.action == "buy" and not ctx.held:
            return Decision("target", weight, reason)
        if signal.action == "sell" and ctx.held:
            return Decision("target", Decimal(0), reason)
        return Decision("hold", None, reason)

    def reject(day, qty):
        return open_rejection(series[indices[day]], qty)

    log = run(bars, policy, cash, lot, reject=reject)
    for row, bar, action in zip(log, bars, actions):
        row.update(code=bar.code, signal=action, open_raw=bar.open_raw, close_raw=bar.close_raw)
    if not allow_unavailable and all(a == "unavailable" for a in actions):
        raise ValueError(f"区间内没有可判断的交易日。{log[-1]['reason']}")
    return log


TRADE_FIELDS = ("交易id", "股票名", "buy-date", "sell-date", "buy-price", "sell-price", "收益率")


def trade_rows(log, names, sessions):
    """按实际成交配对。用交易所日历核对 T+1，不能用下一条有报价的日线代替。"""
    following = {str(t): str(n) for t, n in zip(sessions, sessions[1:])}
    trades, opened, pending = [], {}, {}
    serials = Counter()
    for row in log:
        code, day = row["code"], str(row["day"])
        qty, planned = int(row["filled_qty"]), int(row["next_qty"])
        # 先消费上一笔意图（包括拒单），再登记本日收盘的新意图。
        order = pending.pop(code, None)
        origin = str(row["order_from"])
        if row["status"] != "no_order":
            if (not order or origin != order[0] or following.get(origin) != day
                    or (qty and qty != order[1])):
                raise ValueError(f"{code} {origin} → {day} 委托不符合信号日 T+1 规则")
        elif order:
            raise ValueError(f"{code} {day} 缺少上一笔委托处理记录")
        if bool(qty) != (row["status"] == "filled"):
            raise ValueError(f"{code} {day} 成交状态与股数不符")
        if planned:
            if row["signal"] != ("buy" if planned > 0 else "sell"):
                raise ValueError(f"{code} {day} 信号与委托方向不符")
            # 按股票在买入委托发出时编号。拒单不产生交易行，也不复用编号。
            if planned > 0:
                serials[code] += 1
            pending[code] = (day, planned, serials[code])
        if not qty:
            continue
        if qty > 0:
            if code in opened:
                raise ValueError(f"{code} {day} 上一笔尚未平仓")
            trade = {"交易id": order[2], "股票": names.get(code) or "NA", "code": code,
                     "buy-date": day, "sell-date": "NA", "buy-signal-date": origin,
                     "buy-price": Decimal(row["open_raw"]), "sell-price": None, "收益率": None}
            trades.append(trade)
            opened[code] = (trade, qty)
        else:
            if code not in opened:
                raise ValueError(f"{code} {day} 缺少对应买入成交")
            trade, bought = opened.pop(code)
            if bought != -qty or day <= trade["buy-date"]:
                raise ValueError(f"{code} {day} 卖出股数或日期与开仓不符")
            trade["sell-date"] = day
            trade["sell-price"] = Decimal(row["open_raw"])
            trade["收益率"] = (trade["sell-price"] - trade["buy-price"]) / trade["buy-price"]
    trades.sort(key=lambda t: (t["buy-date"], t["code"]))
    return trades


def trade_detail(trade):
    """股票代码与该股的委托序号共同构成交易 ID。"""
    return {
        "交易id": f"{trade['code']}-{trade['交易id']:03d}",
        "股票名": trade["股票"],
        "buy-date": trade["buy-date"],
        "sell-date": trade["sell-date"],
        "buy-price": f"{trade['buy-price']:.2f}",
        "sell-price": f"{trade['sell-price']:.2f}" if trade["sell-price"] is not None else "NA",
        "收益率": f"{trade['收益率']:.2%}" if trade["收益率"] is not None else "NA",
    }


def trade_summary(trades):
    """按未舍入的单笔收益率统计。已平仓交易等权，未平仓只计数。"""
    wins = losses = flat = opened = 0
    gains = declines = Decimal(0)
    for trade in trades:
        rate = trade["收益率"]
        if rate is None:
            opened += 1
        elif rate > 0:
            wins += 1
            gains += rate
        elif rate < 0:
            losses += 1
            declines += rate
        else:
            flat += 1

    closed = wins + losses + flat
    win_rate = f"{Decimal(wins) / closed:.2%}" if closed else "NA"
    avg_win = gains / wins if wins else None
    avg_loss = declines / losses if losses else None
    ratio = f"{avg_win / abs(avg_loss):.2f}" if wins and losses else "NA"
    # 持平收益为零，仍参与胜率和期望的分母。避免用展示值反推期望。
    expectation = (gains + declines) / closed if closed else None

    def percent(value):
        if value is None:
            return "NA"
        return f"{value:+.2%}" if value else "0.00%"

    return "\n".join((
        f"交易次数        {closed} 笔",
        f"盈利次数        {wins} 笔",
        f"亏损次数        {losses} 笔",
        f"持平次数        {flat} 笔",
        f"未平仓次数      {opened} 笔",
        "",
        f"胜率            {win_rate}",
        f"平均盈利率      {percent(avg_win)}",
        f"平均亏损率      {percent(avg_loss)}",
        f"盈亏比          {ratio}",
        f"单笔收益期望    {percent(expectation)}",
    ))


def summarize(log, cash):
    """开仓和平仓按实际成交配对。期末未卖出的头寸计入权益，不计入已平仓胜率。"""
    peak, drawdown = cash, Decimal(0)
    entry = None
    profits = []
    rejected = 0
    for row in log:
        equity = row["equity"]
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
        if row["filled_qty"] > 0:
            entry = row["open_raw"]
        elif row["filled_qty"] < 0:
            profits.append((row["open_raw"] - entry) * -row["filled_qty"])
            entry = None
        if row["status"] not in ("no_order", "filled"):
            rejected += 1
    return dict(final=log[-1]["equity"], profit=log[-1]["equity"] - cash,
                rate=log[-1]["equity"] / cash - 1, drawdown=drawdown, rejected=rejected,
                signals=Counter(r["signal"] for r in log), closed=len(profits),
                wins=sum(p > 0 for p in profits), held=log[-1]["held"])
