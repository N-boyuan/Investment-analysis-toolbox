"""功能：采集沪深 A 股行情与资金数据，打印六个指数、市场广度、阿姆氏指标、
成交额、估值、行业和资金净额。明细保存在 workspace/market/reports/<交易日>/。

用法：在项目根目录运行。默认北京时间收盘前查上一交易日，收盘后查当天。
    python -m src.user.market
    python -m src.user.market --date 2026-12-14 --refresh
    python -m src.user.market --date 2026-12-14 --offline

仅复算单日广度时用位置参数，默认读取日报 CSV，输出 JSON：
    python -m src.user.market 2026-12-14 --source baostock-cache --save
"""
import argparse
import json
import sys
from datetime import date, datetime, timedelta
from decimal import InvalidOperation
from http.client import HTTPException
from pathlib import Path

from src.data.base import Backend
from src.data.baostock_cache import BaoStockCache
from src.data.report_csv import ReportCSV
from src.data.storage import CN, MARKET, MARKET_DATA
from src.features.breadth import breadth
from src.reports import fund_flow, market_report

ROOT = Path(__file__).resolve().parents[2]


def analyze(source: Backend, day: date) -> dict:
    """只作单日分布描述。改变解读方式只改这里，不给底层指标函数添加阈值。"""
    m = breadth(source.cross_section(day))
    t = m["trin_volume"]
    if t is None:
        label = "涨跌组不可比较"
    elif t > 1:
        label = "下跌组平均成交股数更高"
    elif t < 1:
        label = "上涨组平均成交股数更高"
    else:
        label = "两组平均成交股数相等"
    return dict(schema="market/v1", day=day.isoformat(), metrics=m, observation=label)


def display(report):
    """终端展示常用读数，完整成分与行业明细保留在报告目录。"""
    def fmt(value, scale=1):
        return "—" if value is None else f"{value * scale:,.2f}"

    data = report.metrics
    m = data["market"]
    day = report.day.isoformat()
    print(f"沪深 A 股  {day}  BaoStock  有效样本 {m['n']} 只")
    print(f"上涨 {m['up']}  下跌 {m['down']}  平盘 {m['flat']}  "
          f"上涨占比 {fmt(m['up_pct'])}%  涨跌幅中位数 {fmt(m['median_pct'])}%")
    print(f"成交额 {fmt(m['amount'], 1e-8)} 亿元  相对前五日均额 {fmt(m['turnover']['ratio_5d'])} 倍  "
          f"正 PE-TTM 中位数 {fmt(m['positive_pe_median'])} 倍")
    print(f"阿姆氏 TRIN（股数）{fmt(m['trin'])}  TRIN（金额）{fmt(m['trin_amount'])}  "
          f"上涨股成交额占比 {fmt(m['up_amount_all_pct'])}%")
    for code, name in market_report.INDEX.items():
        t = data["indices"][code]
        print(f"{name}  收盘 {fmt(report.closes[code].get(day))}  当日 {fmt(t.get('change_pct'))}%  "
              f"20 日 {fmt(t.get('return20_pct'))}%  60 日 {fmt(t.get('return60_pct'))}%")
    ranked = sorted(((s, v["median_pct"]) for s, v in data["sectors"].items()
                     if s != "未分类" and v["n"] >= 5), key=lambda pair: -pair[1])
    if ranked:
        for title, items in [("居前", ranked[:3]), ("居后", ranked[-3:])]:
            print(f"行业涨跌幅中位数{title}  " + "  ".join(f"{s} {v:+.2f}%" for s, v in items))


def daily(args):
    now = datetime.now(CN)
    end = args.date or (now.date() - timedelta(days=1) if now.hour < 15 else now.date())
    report = market_report.generate(end, offline=args.offline, refresh=args.refresh, with_turnover=True)
    display(report)
    try:
        flow = fund_flow.generate(report.day, offline=args.offline, prefer_cache=not args.refresh)
        print("东方财富主力净流入（亿元）", end="")
        for n, values in flow.data["net_by_sessions"].items():
            amount = "—" if values is None else f"{values['main'] / 1e8:+,.2f}"
            print(f"  {n} 日 {amount}", end="")
        print()
    except (OSError, HTTPException, KeyError, ValueError) as exc:
        print(f"资金流向不可用，保留行情指标。{exc}", file=sys.stderr)
    print("明细目录", report.path.parent)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=date.fromisoformat, help="完整日报的截至日期")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="按指定交易日离线复算日报")
    mode.add_argument("--refresh", action="store_true", help="重新采集日报数据")
    parser.add_argument("day", nargs="?", type=date.fromisoformat, help="交易日 YYYY-MM-DD，不自动回退")
    parser.add_argument("--source", choices=("csv","baostock-cache"), default=None,
                        help="使用市场日报 CSV 或 BaoStock 日线缓存，均不联网")
    parser.add_argument("--root", type=Path, help="指定含日期子目录的报告或缓存根目录")
    parser.add_argument("--save", action="store_true", help="额外写入 workspace/runs 的唯一目录")
    args = parser.parse_args()
    if not args.day:
        if args.source or args.save or args.root:
            parser.error("快速查询选项需要位置参数 YYYY-MM-DD")
        try:
            daily(args)
            return 0
        except (OSError, RuntimeError, ValueError, KeyError, HTTPException) as exc:
            print(f"大盘数据不可用。{exc}", file=sys.stderr)
            return 3
    if args.date or args.offline or args.refresh:
        parser.error("快速查询只读本地，不能混用日报选项")
    args.source = args.source or "csv"
    # 只在入口处创建具体数据源，底层无需了解该脚本的偏好。
    if args.source == "csv":
        source = ReportCSV(args.root or MARKET / "reports")
    else:
        source = BaoStockCache(args.root or MARKET_DATA)
    try:
        result = analyze(source, args.day)
        result["source"] = args.source
        if args.save:
            from uuid import uuid4
            folder = ROOT / "workspace" / "runs" / uuid4().hex
            folder.mkdir(parents=True)
            path = folder / "market.json"
            result["artifact"] = path.relative_to(ROOT).as_posix()
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, InvalidOperation, TypeError) as exc:
        print(f"无法读取或保存指定日的数据，请核对日期、来源与目录。{exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
