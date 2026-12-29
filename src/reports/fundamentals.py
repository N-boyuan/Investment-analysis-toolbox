"""按公告日期筛选个股财报，生成估值、盈利和价格趋势报告。"""
import json

from src.data.storage import atomic, read, table
from src.features.financial import summarize
from src.features.price import technical
from src.values import number


def analyze(root, end, codes, quarters):
    """生成个股独立报告，返回按股票代码索引的指标，供后续分析直接使用。"""
    day = end.isoformat()
    folder = root / "data" / day
    results = {}
    for code in codes:
        snapshots = read(folder, "snapshot_" + code)
        price = snapshots[0] if snapshots else {}
        trend = technical(read(folder, "history_" + code), day)
        raw = read(folder, f"statements_{quarters}_{code}")
        # CSV 也不能导出历史决策日之后才公布的报表。
        rows = [r for r in raw if r["pubDate"] and r["pubDate"] <= day]
        by_period, latest, change = summarize(rows, day)
        period = latest.get("statDate")
        curr = by_period.get(period, {})
        roe = number(latest.get("roeAvg"))
        result = dict(date=day, code=code, snapshot=price, technical=trend, latest_profit=latest,
                      roe_yoy_change_pp=change, statements=by_period)
        out = root/"reports"/day/code
        atomic(out/"metrics.json",json.dumps(result,ensure_ascii=False,indent=2).encode())
        keys = list(dict.fromkeys(k for r in rows for k in r)) or ["category","code","statDate","pubDate"]
        atomic(out/"statements.csv",table([{k:r.get(k) for k in keys} for r in rows]) if rows
               else (",".join(keys)+"\n").encode("utf-8-sig"))
        def fmt(value, scale=1):
            n = number(value)
            return "—" if n is None else f"{n*scale:,.2f}"
        lines = [f"# {price.get('name',code)}（{code}）基本面 · {day}", "",
                 f"当日收盘 {fmt(price.get('close'))} 元，PE-TTM {fmt(price.get('pe_ttm'))} 倍，PB-MRQ {fmt(price.get('pb_mrq'))} 倍。",
                 f"最近盈利报告期 {period or '—'}，公告日 {latest.get('pubDate','—')}。加权 ROE {fmt(roe,100)}%，较上年同期变化 {fmt(change)} 个百分点。",
                 f"同期净利润 {fmt(latest.get('netProfit'),1e-8)} 亿元，净利润同比增长率 {fmt(curr.get('growth',{}).get('YOYNI'),100)}%。",
                 f"同期流动比率 {fmt(curr.get('balance',{}).get('currentRatio'))}，经营现金流占营业收入比率 {fmt(curr.get('cashflow',{}).get('CFOToOR'),100)}%。",
                 f"价格参考：近 60 个有效交易日收益 {fmt(trend.get('return60_pct'))}%。空值显示为 —。"]
        atomic(out/"基本面.md",("\n".join(lines)+"\n").encode())
        results[code] = result
    return results
