"""生成沪深市场与行业日报，返回指数、广度和逐股明细。"""
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.data.baostock_api import capture_market
from src.data.base import A_SHARE
from src.data.storage import MARKET, atomic, market_data, read, table
from src.features.breadth import report_breadth
from src.features.price import technical, turnover_window
from src.values import number

INDEX = {"sh.000001": "上证综指", "sz.399001": "深证成指", "sz.399006": "创业板指",
         "sh.000300": "沪深300", "sh.000905": "中证500", "sh.000852": "中证1000"}


@dataclass(frozen=True)
class MarketReport:
    """同一次计算的结果。day 是实际交易日，metrics 与磁盘 JSON 口径相同。"""
    day: date
    path: Path
    metrics: dict
    stocks: list[dict]
    closes: dict[str, dict[str, float]]
    breadth_by_day: dict[str, dict | None]


def _historical_breadth(bars, day):
    """历史快照可能只有日线。按当日状态筛选，不套用本日交易名单。"""
    stocks = {}
    for r in bars:
        code = r["code"]
        if r["date"] != day or code in stocks:
            raise ValueError("错日或重复日线 " + code)
        if not A_SHARE.fullmatch(code) or r["tradestatus"] != "1":
            continue
        pct = number(r["pctChg"])
        if pct is None or (number(r["preclose"]) or 0) <= 0 or (number(r["volume"]) or 0) <= 0:
            continue
        stocks[code] = dict(change_pct=pct, amount=number(r["amount"]), volume=int(r["volume"]), pe_ttm=None)
    return report_breadth(list(stocks.values())) if stocks else None


def _build(root, day, indices) -> MarketReport:
    """按照当日可比名单分组，保留被剔除股票和原因，便于复核有效样本。"""
    folder = market_data(root) / day
    out = root / "reports" / day
    matching = A_SHARE.fullmatch

    universe = {r["code"]: r for r in read(folder, "universe") if matching(r["code"])}
    industry = {r["code"]: r["industry"] for r in read(folder, "industry") if r["updateDate"] <= day}
    raw = {}
    for r in read(folder, "bars"):
        code = r["code"]
        if matching(code):
            if r["date"] != day or code in raw:
                raise ValueError(f"日线重复或日期错误 {code}")
            raw[code] = r
    active = {c for c,r in universe.items() if r["tradeStatus"] == "1"}
    stocks, excluded = {}, {}
    for c in sorted(active):
        r = raw.get(c)
        if not r or r["tradestatus"] != "1":
            excluded[c] = "日线缺失或状态不一致"
            continue
        pct, volume = number(r["pctChg"]), number(r["volume"])
        if pct is None or (number(r["preclose"]) or 0)<=0 or (volume or 0)<=0:
            excluded[c] = "缺少可比前收盘、涨跌幅或有效成交量"
            continue
        stocks[c] = dict(code=c, name=universe[c]["code_name"], industry=industry.get(c) or "未分类",
                         close=number(r["close"]), change_pct=pct, volume=int(volume),
                         amount=number(r["amount"]), turn_pct=number(r["turn"]), pe_ttm=number(r["peTTM"]),
                         pb_mrq=number(r["pbMRQ"]), ps_ttm=number(r["psTTM"]), st=r["isST"])
    if not stocks:
        raise ValueError("无有效沪深 A 股样本")
    rows = list(stocks.values())
    market = report_breadth(rows)
    history = {c: read(folder, "history_" + c) for c in dict.fromkeys([*indices, "sh.000300"])}
    dates = sorted({r["date"] for r in history["sh.000300"] if r["date"] <= day})
    sessions = dates[-6:]
    daily_bars = {d: read(folder.parent / d, "bars") for d in sessions
                  if (folder.parent / d / "bars.json.gz").exists()}
    market["turnover"] = turnover_window(daily_bars, sessions, day, matching)
    # 每个行业与指数成分使用同一个公式，但名单不同。
    by_sector = defaultdict(list)
    for r in rows:
        by_sector[r["industry"]].append(r)
    sectors = {s: report_breadth(v) for s,v in sorted(by_sector.items())}
    members = {}
    for code,key in [("sh.000300","hs300"),("sh.000905","zz500")]:
        codes = {r["code"] for r in read(folder, key) if r["updateDate"] <= day}
        members[code] = dict(members=len(codes), **report_breadth([stocks[c] for c in sorted(codes) if c in stocks]))
    trends = {c:technical(history[c],day) for c in indices}
    closes = {c: {r["date"]: float(r["close"]) for r in history[c]
                  if r["date"] <= day and r["close"]} for c in indices}
    # 复用量比窗口中已加载的日线。缺少快照时保留日期和空值。
    series = {d: _historical_breadth(daily_bars.get(d, []), d) for d in sessions if d != day}
    series[day] = market
    def fmt(n):
        return "—" if n is None else f"{n:,.2f}"

    ratio = market["trin"]
    view = ("单只上涨股票的平均成交量高于下跌股票" if ratio < 1 else
            "单只下跌股票的平均成交量高于上涨股票" if ratio > 1 else "两组平均成交量相等") if ratio is not None else "单边市场或数据不足"
    lines = [f"# 沪深 A 股盘后分析 · {day}", "",
             f"来源 BaoStock。证券名单 {len(universe)} 只，当日交易状态正常 {len(active)} 只，指标有效 {len(rows)} 只，剔除 {len(excluded)} 只。",
             f"上涨 {market['up']} 只，下跌 {market['down']} 只，平盘 {market['flat']} 只。上涨占比 {fmt(market['up_pct'])}%，涨跌幅中位数 {fmt(market['median_pct'])}%。",
             f"有效样本成交额 {fmt(market['amount']/1e8 if market['amount'] is not None else None)} 亿元，正 PE 股票的滚动市盈率中位数 {fmt(market['positive_pe_median'])} 倍。",
             f"股数版 TRIN 为 **{fmt(ratio)}**，{view}。上涨股成交 {market['up_volume']:,} 股，下跌股成交 {market['down_volume']:,} 股。", "",
             "## 资金分布与参与度", "",
             f"含平盘的涨额占比 {fmt(market['up_amount_all_pct'])}%，减去上涨占比后，额价差为 {fmt(market['amount_gap_all_pp'])} 个百分点。",
             f"金额版 TRIN 为 {fmt(market['trin_amount'])}。广度、额价差与金额版 TRIN 共用涨跌分组，合为一组证据。",
             f"全市场成交额相对前 5 个交易日均值为 {fmt(market['turnover']['ratio_5d'])} 倍。缺少完整窗口时显示为 —。", "",
             "## 指数", "", "|指数|日涨跌 %|20 日收益 %|60 日收益 %|120 日最大回撤 %|成分 TRIN|有效/名单|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for c,name in indices.items():
        t,m = trends[c],members.get(c,{})
        cov = f"{m['n']}/{m['members']}" if m else "—"
        lines.append("|"+ "|".join([name,*[fmt(t.get(k)) for k in ("change_pct","return20_pct","return60_pct","drawdown120_pct")],
                                      fmt(m.get("trin")),cov])+"|")
    lines += ["", "## 行业广度", "", "按个股涨跌幅中位数排序，列出至少 5 只有效样本的前五和后五行业。完整行业见 sectors.csv。", "",
              "|行业|有效股票|涨跌中位数 %|上涨占比 %|TRIN|","|---|---:|---:|---:|---:|"]
    ranked = sorted((s for s in sectors if s!="未分类" and sectors[s]["n"]>=5),key=lambda s:-sectors[s]["median_pct"])
    for s in dict.fromkeys(ranked[:5]+ranked[-5:]):
        a=sectors[s]
        lines.append(f"|{s}|{a['n']}|{fmt(a['median_pct'])}|{fmt(a['up_pct'])}|{fmt(a['trin'])}|")
    audit=dict(listed=len(universe),active=len(active),included=len(rows),excluded=excluded,
               bars_outside_universe=sorted(set(raw)-set(universe)),unknown_industry=sum(r["industry"]=="未分类" for r in rows))
    full=dict(date=day,source="BaoStock",coverage=audit,market=market,indices=trends,
              index_breadth=members,sectors=sectors)
    atomic(out/"stocks.csv",table(rows))
    atomic(out/"sectors.csv",table([dict(industry=s,**v) for s,v in sectors.items()]))
    atomic(out/"metrics.json",json.dumps(full,ensure_ascii=False,indent=2,allow_nan=False).encode())
    atomic(out/"日报.md",("\n".join(lines)+"\n").encode())
    return MarketReport(date.fromisoformat(day), out/"日报.md", full, rows, closes, series)


def report(root, day, indices):
    """保留已有的本地报表接口，返回 Markdown 路径。"""
    return _build(root, day, indices).path


def generate(end: date, *, offline=False, refresh=False, with_turnover=False, root=MARKET) -> MarketReport:
    """按截至日生成市场日报。离线时 end 必须是已有快照的交易日。"""
    if offline and refresh:
        raise ValueError("离线模式无法刷新行情")
    day = end.isoformat() if offline else capture_market(
        root, end, INDEX, refresh=refresh, with_turnover=with_turnover)
    if date.fromisoformat(day) > end:
        raise ValueError("行情日期晚于请求截至日")
    return _build(root, day, INDEX)
