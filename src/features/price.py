"""对截至分析日的行情计算技术指标和成交活跃度，无文件或网络访问。"""
from math import sqrt
from statistics import mean, stdev

from src.values import number


def turnover_window(daily_bars, sessions, day, matching):
    """以当日成交额除以前五个交易日均值。缺日或缺金额时不缩短窗口。"""
    totals = {}
    for session, bars in daily_bars.items():
        amounts = {}
        for bar in bars:
            code = bar["code"]
            if not matching(code) or bar["tradestatus"] != "1":
                continue
            if bar["date"] != session or code in amounts:
                raise ValueError(f"{session} 成交额数据重复或错日 {code}")
            if (number(bar["volume"]) or 0) > 0:
                amounts[code] = number(bar["amount"])
        if amounts and all(v is not None and v >= 0 for v in amounts.values()):
            totals[session] = sum(amounts.values())
    ratio = None
    if len(sessions) == 6 and sessions[-1] == day and all(d in totals for d in sessions):
        baseline = mean(totals[d] for d in sessions[:-1])
        if baseline > 0:
            ratio = totals[day] / baseline
    return dict(amount_by_date=totals, ratio_5d=ratio)


def technical(history, day):
    """均线取 N 个有效收盘价，收益率需要 N+1 个。停牌时不拿旧价格充当今日行情。"""
    bars = sorted((r for r in history if r["date"] <= day and r["tradestatus"] != "0"
                   and (number(r["close"]) or 0) > 0), key=lambda r: r["date"])
    if not bars or bars[-1]["date"] != day:
        return {}
    prices = [float(r["close"]) for r in bars]
    changes = [number(r["pctChg"]) for r in bars[-20:]]
    out = {"change_pct": number(bars[-1]["pctChg"]), "observations": len(prices)}
    for window in (20, 60, 120):
        out[f"ma{window}"] = mean(prices[-window:]) if len(prices)>=window else None
        out[f"return{window}_pct"] = (prices[-1]/prices[-window-1]-1)*100 if len(prices)>window else None
    out["above_ma20"] = prices[-1] > out["ma20"] if out["ma20"] else None
    out["vol20_pct"] = stdev(changes)*sqrt(252) if len(changes)==20 and None not in changes else None
    peak, worst = 0, 0
    for price in prices[-120:]:
        peak = max(peak, price)
        worst = min(worst, price/peak-1)
    out["drawdown120_pct"] = worst*100 if len(prices)>=120 else None
    return out
