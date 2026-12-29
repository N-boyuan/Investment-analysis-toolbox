"""用已有回测引擎逐股回放，按真实卖出成交日构建滚动统计。"""
from datetime import date
from decimal import Decimal
from src.backtests.replay import replay, trade_rows
from src.backtests.market import spans


def rolling_closed(sessions, profits, signals):
    """仅纳入截至当天已卖出的交易，统计最近 20、60 个交易日。"""
    rows = []
    for i, day in enumerate(sessions):
        row = {"signals": signals[day]}
        for n in (20, 60):
            if i+1 < n:
                continue
            rates = [p for d in sessions[i+1-n:i+1] for p in profits[d]]
            row[f"n{n}"] = len(rates)
            if rates:
                row[f"win{n}"] = 100 * sum(r > 0 for r in rates) / len(rates)
                row[f"mean{n}"] = 100 * sum(rates) / len(rates)
                wins = [r for r in rates if r > 0]
                losses = [r for r in rates if r < 0]
                if wins and losses:
                    row[f"ratio{n}"] = -sum(wins)*len(losses)/(sum(losses)*len(wins))
        rows.append(row)
    return rows


def monitor(quotes, dates, strategies):
    """同一窗口热身，沿用 test 的现金、仓位和每批股数。信号数按模拟账户状态统计。"""
    begin = max(s.min_days for s in strategies.values()) - 1
    sessions = dates[begin:]
    profits = {k: {d: [] for d in sessions} for k in strategies}
    signals = {k: dict.fromkeys(sessions, 0) for k in strategies}
    for code, bars, first, stop in spans(quotes, dates, begin):
        lot = 200 if code.startswith("sh.68") else 100
        for key, strategy in strategies.items():
            log = replay(strategy, bars[:stop], first, Decimal(100000), lot, Decimal("0.9"),
                         sessions=dates[:stop], allow_unavailable=True)
            for r in log:
                if r["next_qty"] > 0:
                    signals[key][r["day"]] += 1
            for trade in trade_rows(log, {}, dates[first:stop]):
                if trade["收益率"] is not None:
                    profits[key][date.fromisoformat(trade["sell-date"])].append(float(trade["收益率"]))
    return dict(days=list(map(str, sessions)), series={
        k: rolling_closed(sessions, profits[k], signals[k]) for k in strategies
    })
