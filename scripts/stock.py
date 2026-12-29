"""功能：打印沪深个股报价、PE、PB、财报 ROE、三年机构预测、复合增长率和 PEG。

用法：在项目根目录运行。沪深代码可带市场前缀，也可直接输入六位数字。
    python -m src.user.stock --stock 600519 sz.300750
    python -m src.user.stock --stock sh.600519 --date 2026-12-14
    python -m src.user.stock --stock 600519 --date 2026-12-14 --offline

默认查询腾讯最新报价，--date 联网取截至该日的 BaoStock 收盘快照。
--refresh 强制更新，--offline 只读指定交易日缓存。数据位于 workspace/fundamentals/data/。
东方财富只提供有限的近期研报明细，历史筛选不能完整重建当时的预测，不用于回测。
"""
import argparse
import json
import sys
from datetime import date, datetime
from http.client import HTTPException

from src.data.baostock_api import capture_quotes
from src.data.base import normalize_code
from src.data.eastmoney import stock_rows
from src.data.storage import CN, FUNDAMENTALS, read
from src.data.tencent import latest_quote
from src.features.financial import valuation

DATA_ERRORS = (OSError, HTTPException, ValueError, RuntimeError, KeyError, TypeError)


def stock_code(value):
    try:
        return normalize_code(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def cached_quote(folder, code):
    """离线允许复用之前查询的带时间戳报价，优先使用指定日期的不复权收盘价。"""
    if (folder / f"snapshot_{code}.json.gz").exists():
        rows = read(folder, "snapshot_" + code)
        if not rows or rows[0]["code"] != code or not rows[0].get("close"):
            raise ValueError("缺少有效收盘价，可能停牌或日线尚未更新")
        return dict(rows[0], price=rows[0]["close"], time=folder.name, source="BaoStock 收盘")
    quote = json.loads((folder / f"tencent_{code}.json").read_text("utf8"))
    if quote["code"] != code or quote["time"][:10] != folder.name:
        raise ValueError("报价代码或日期不匹配")
    return quote


def collect(code, actual=None, *, offline=False, refresh=False, root=FUNDAMENTALS):
    """报价决定数据截止日。财报与预测单独加载，任何一项缺失都保留其余可用指标。"""
    if actual is None:
        if offline:
            raise ValueError("离线查询需要指定交易日")
        quote = latest_quote(root, code)
        actual = date.fromisoformat(quote["time"][:10])
    else:
        quote = cached_quote(root / "data" / str(actual), code)
    sources = []
    for kind, label in [("financials", "财报"), ("forecasts", "预测")]:
        try:
            rows = stock_rows(root / "data" / str(actual), code, kind, offline=offline, refresh=refresh)
        except DATA_ERRORS as exc:
            print(f"{code} {label}不可用。{exc}", file=sys.stderr)
            rows = []
        sources.append(rows)
    return quote, valuation(quote, *sources, actual)


def display(q, result):
    def fmt(value, unit="", scale=1):
        return "—" if value is None else f"{value * scale:,.2f}{unit}"

    stamp = q["time"].replace("T", " ")[:19]
    print(f"\n{q['name']}（{q['code']}）  {q['source']}  {stamp} 北京时间")
    print(f"股价 {fmt(q['price'], ' 元')}  涨跌 {fmt(q.get('change_pct'), '%')}  "
          f"PE-TTM {fmt(q.get('pe_ttm'))}  PB {fmt(q.get('pb_mrq'))}")
    if "pe_static" in q:
        print(f"静态 PE {fmt(q['pe_static'])}  动态 PE {fmt(q['pe_dynamic'])}")
    latest = result["latest"]
    if latest:
        print(f"{latest['period']} 报告期累计加权 ROE {fmt(latest['roe_pct'], '%')}  "
              f"每股净资产 {fmt(latest['bps'], ' 元')}  公告 {latest['published']}")
    if not result["years"]:
        print("缺少已披露的年度基准，无法计算三年预测和 PEG。")
        return
    for i, item in enumerate(result["years"]):
        label = "预测" if i else "实际"
        counts = (f"  样本 {item['profit_count']}/{item['eps_count']} 家（利润/EPS）" if i else "")
        if not i:
            if item["eps_count"]:
                counts += "  EPS 取研报实际列"
            if result["annual"]:
                counts += "  年报 ROE " + fmt(result["annual"]["roe_pct"], "%")
        print(f"{item['year']} {label}  归母净利润 {fmt(item['profit'], ' 亿元', 1e-8)}  "
              f"EPS {fmt(item['eps'], ' 元')}{counts}")
    print(f"三年预测复合增长率  归母净利润 {fmt(result['profit_cagr_pct'], '%')}  "
          f"EPS {fmt(result['eps_cagr_pct'], '%')}")
    print(f"首年预测 PE {fmt(result['forward_pe'])}  首年估算 ROE {fmt(result['forward_roe_pct'], '%')}  "
          f"PEG-TTM {fmt(result['peg'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stock", type=stock_code, nargs="+", required=True, help="一只或多只沪深股票")
    parser.add_argument("--date", type=date.fromisoformat, help="截至日期 YYYY-MM-DD")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="使用指定交易日缓存")
    mode.add_argument("--refresh", action="store_true", help="强制更新缓存")
    args = parser.parse_args()
    if args.offline and not args.date:
        parser.error("--offline 需要指定 --date")
    if args.date and args.date > datetime.now(CN).date():
        parser.error("截至日期不能晚于今天")
    codes = list(dict.fromkeys(args.stock))
    actual = args.date
    if args.date and not args.offline:
        try:
            actual = capture_quotes(FUNDAMENTALS, args.date, codes, refresh=args.refresh)
        except DATA_ERRORS as exc:
            print(f"收盘行情采集失败。{exc}", file=sys.stderr)
            return 3
    failed = False
    for code in codes:
        try:
            display(*collect(code, actual, offline=args.offline, refresh=args.refresh))
        except DATA_ERRORS as exc:
            failed = True
            print(f"{code} 行情不可用。{exc}", file=sys.stderr)
    print("\n东方财富近 180 天可见研报，每家机构取最新一份后等权平均。— 表示缺失或不适用。")
    print("估算 ROE = 首年预测 EPS / 最新每股净资产。PEG-TTM = 滚动 PE / EPS 年复合增长率的百分数值，二者须为正。")
    return 3 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
