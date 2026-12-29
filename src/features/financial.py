"""按公告与报告期归并报表，计算 ROE 变化和机构预测估值。"""
from datetime import timedelta
from statistics import mean

from src.values import number


def summarize(rows, day):
    """同一报告期、同一类别保留截至当日最后发布的版本，缺少去年同期则不算同比。"""
    by_period = {}
    for r in sorted(rows, key=lambda r: r["pubDate"]):
        if r["pubDate"] and r["pubDate"] <= day:
            by_period.setdefault(r["statDate"], {})[r["category"]] = r
    profits = [p["profit"] for _, p in sorted(by_period.items(), reverse=True) if "profit" in p]
    latest = profits[0] if profits else {}
    period = latest.get("statDate")
    prev = next((r for r in profits[1:] if r["statDate"][4:] == period[4:]
                 and int(r["statDate"][:4]) == int(period[:4])-1), {})
    roe = number(latest.get("roeAvg"))
    old = number(prev.get("roeAvg"))
    # BaoStock 的 ROE 为比例，两个比例之差乘 100 表示百分点。
    change = (roe-old)*100 if roe is not None and old is not None else None
    return by_period, latest, change


def _growth(start, end, years):
    """返回百分数值。亏损、从零起步或跨零时不使用复合增长率。"""
    if (start or 0) > 0 and (end or 0) > 0:
        return ((end / start) ** (1 / years) - 1) * 100
    return None


def valuation(quote, filings, reports, day):
    """对当日已披露的年报和近 180 天机构预测做等权统计，输出未来三年估值。

    年度从最近已披露年报推算。只用同一机构最新研报，避免高频发报告的机构
    权重过高。每股收益和归母净利润各自统计样本数，不能把缺失填成零。
    """
    cutoff = day.isoformat()
    earliest = (day - timedelta(days=180)).isoformat()
    visible = [r for r in filings if r["published"] <= cutoff and r["period"] <= cutoff]
    visible.sort(key=lambda r: (r["period"], r["published"]), reverse=True)
    latest = visible[0] if visible else {}
    annual = next((r for r in visible if r["period"].endswith("-12-31")), {})
    recent = [r for r in reports if earliest <= r["published"] <= cutoff]
    last = {}
    for r in recent:
        last[r["org"]] = max(last.get(r["org"], ""), r["published"])
    sample = {(r["org"], r["year"]): r for r in recent if r["published"] == last[r["org"]]}
    # 财报接口缺失时仍可按研报实际年度展示预测，无须猜测年报是否已经公布。
    base = int(annual["period"][:4]) if annual else max(
        (r["year"] for r in sample.values() if r["actual"] and r["year"] < day.year), default=None)
    result = dict(latest=latest, annual=annual, base_year=base, years=[], eps_cagr_pct=None,
                  profit_cagr_pct=None, peg=None, forward_pe=None, forward_roe_pct=None)
    if base is None:
        return result
    for year in range(base, base + 4):
        rows = [r for r in sample.values() if r["year"] == year and r["actual"] == (year == base)]
        item = dict(year=year)
        for key in ("eps", "profit"):
            values = [r[key] for r in rows if r[key] is not None]
            item[key] = mean(values) if values else None
            item[key + "_count"] = len(values)
        result["years"].append(item)

    start, first, _, end = result["years"]
    # 研报实际 EPS 与预测 EPS 使用相同的股本口径。归母净利润优先使用年报原值。
    if annual.get("profit") is not None:
        start["profit"] = annual["profit"]
    if start["eps"] is None:
        start["eps"] = annual.get("eps")
    for key in ("eps", "profit"):
        result[key + "_cagr_pct"] = _growth(start[key], end[key], 3)
    growth, pe = result["eps_cagr_pct"], quote.get("pe_ttm")
    if (pe or 0) > 0 and (growth or 0) > 0:
        result["peg"] = pe / growth
    if (first["eps"] or 0) > 0 and (quote.get("price") or 0) > 0:
        result["forward_pe"] = quote["price"] / first["eps"]
    if first["eps"] is not None and (latest.get("bps") or 0) > 0:
        result["forward_roe_pct"] = first["eps"] / latest["bps"] * 100
    return result
