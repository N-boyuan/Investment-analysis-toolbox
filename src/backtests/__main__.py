"""项目根目录运行 python -m src.backtests --help。"""
import argparse
import sys
from contextlib import ExitStack
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.data.base import normalize_code
from src.data.stock_days import Quotes
from src.data.storage import CN, atomic, table
from .replay import TRADE_FIELDS, replay, trade_detail, trade_rows, trade_summary
from .strategy import LABELS, load_strategy
from .market import market_replay
from duckdb import Error as DuckDBError


def decimal_arg(value):
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"请输入数字，收到 {value}") from exc


def parser():
    cli = argparse.ArgumentParser(prog="backtest", description="沪深 A 股日线策略 | BaoStock | 收盘判断、下一交易日开盘尝试成交")
    sub = cli.add_subparsers(dest="command", required=True)
    test = sub.add_parser("test", help="单股或全市场历史回测，从空仓开始")
    run = sub.add_parser("run", help="只在最近完整交易日 T 收盘判断下一交易日的买卖信号")
    for p in (test, run):
        p.add_argument("strategy", help="可信的策略 .py 文件相对路径或绝对路径")
        p.add_argument("--code", "--stock", help="如 002080 或 sz.002080，省略即沪深全市场")
        p.add_argument("--offline", action="store_true", help="只使用已缓存的日历和行情")
        p.add_argument("--output", type=Path, help="保存 CSV，test 写逐笔交易，run 只写买卖信号")
    test.add_argument("--end", type=date.fromisoformat, help="截至 YYYY-MM-DD，默认北京时间最近已收盘交易日")
    span = test.add_mutually_exclusive_group()
    span.add_argument("--start", type=date.fromisoformat, help="从 YYYY-MM-DD 起计算，含首尾交易日")
    span.add_argument("--days", type=int, help="最近 N 个交易日，默认 120")
    test.add_argument("--cash", type=decimal_arg, default=Decimal(100000), help="初始现金，默认 100000 元")
    test.add_argument("--lot", type=int, help="每批股数，默认科创板 200，其他 100")
    test.add_argument("--weight", type=decimal_arg, default=Decimal("0.9"), help="买入目标仓位 (0,1]，默认 0.9")
    run.add_argument("--held-days", type=int, help="仅配合 --code 使用，0 或省略查买入，正数查卖出，买入日算第 1 日")
    return cli


def backtest(args, data, strategy, end):
    if (not args.cash.is_finite() or args.cash <= 0 or not args.weight.is_finite()
            or not 0 < args.weight <= 1 or (args.lot is not None and args.lot < 1)):
        raise ValueError("资金和每批股数须为正，买入仓位须在 (0,1] 内")
    dates, begin = data.calendar(end, strategy.min_days - 1, args.start, args.days)
    if not args.code:
        names = data.market_names(dates[-1]) if args.output else {}
        trades = market_replay(data, strategy, dates, begin, args.cash, args.weight, args.lot, names)
    else:
        bars = data.single(dates, args.code)
        lot = args.lot or (200 if args.code.startswith("sh.68") else 100)
        log = replay(strategy, bars, begin, args.cash, lot, args.weight, sessions=dates)
        names = data.stock_names({args.code}, dates[-1]) if any(r["filled_qty"] > 0 for r in log) else {}
        trades = trade_rows(log, names, dates[begin:])
    # 用实际交易日历界定回测区间，排除预热期，保留没有成交的日期。
    return trades, dates[begin], dates[-1]


def report_trades(args, trades, strategy_name, first_day, last_day):
    """全市场或已指定文件时终端只显示汇总，避免刷屏。"""
    if args.output:
        rows = [trade_detail(t) for t in trades]
        header = ",".join(TRADE_FIELDS) + "\r\n"
        atomic(args.output, table(rows) if rows else header.encode("utf-8-sig"))
    elif args.code and trades:
        print(" | ".join(TRADE_FIELDS))
        for trade in trades:
            row = trade_detail(trade)
            print(" | ".join(row[key] for key in TRADE_FIELDS))
    print("================ 回测总结 ================")
    print(f"策略名称        {strategy_name}")
    print(f"回测区间        {first_day} ~ {last_day}\n")
    print(trade_summary(trades))
    print("==========================================")


def latest_signals(args, data, strategy, cutoff):
    """只判断收盘日 T。T 之前的行情仅供策略计算，不模拟成交或推算持仓。"""
    held = args.held_days or 0
    target = "sell" if held else "buy"
    dates, _ = data.calendar(cutoff, strategy.min_days - 1, days=1)
    day = dates[-1]
    if args.code:
        items = [(args.code, data.single(dates, args.code))]
        names = data.stock_names({args.code}, day)
    else:
        names = data.market_names(day)
        items = data.histories(dates)

    results = []
    for code, bars in items:
        # 历史窗口内可能出现已退出当日股票池的代码，不能退回最后一次有报价的日期。
        if not args.code and bars[-1] is None:
            continue
        signal, reason = strategy.evaluate(bars, held)
        name = names.get(code) or "NA"
        if signal and signal.action == target:
            results.append(dict(day=day, code=code, name=name, action=target, reason=reason))
            if not args.output:
                print(code, name, LABELS[target], reason)
        elif args.code:
            message = f"未触发{LABELS[target]}" if signal else "无法判断"
            print(code, name, message, reason)
    print(f"信号日 T {day}  下一交易日 T+1  {LABELS[target]} {len(results)} 只")
    return results


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.command == "run" and args.held_days is not None:
        if not args.code or args.held_days < 0:
            cli.error("--held-days 仅用于指定 --code 的单股查询，且不能为负")
    try:
        if args.output and args.output.suffix.lower() != ".csv":
            raise ValueError("--output 请指定 .csv 文件")
        if args.code:
            args.code = normalize_code(args.code)
        now = datetime.now(CN)
        cutoff = now.date() - timedelta(days=int(now.hour < 15))
        end = (args.end or cutoff) if args.command == "test" else cutoff
        if end > cutoff:
            raise ValueError("截止日不能晚于北京时间最近已收盘日期")
        strategy = load_strategy(args.strategy)
        if args.command == "test":
            with ExitStack() as stack:
                trades, first, last = backtest(args, Quotes(stack, offline=args.offline), strategy, end)
            report_trades(args, trades, strategy.name, first, last)
            return 0
        with ExitStack() as stack:
            rows = latest_signals(args, Quotes(stack, offline=args.offline), strategy, cutoff)
        if args.output:
            header = "day,code,name,action,reason\r\n"
            atomic(args.output, table(rows) if rows else header.encode("utf-8-sig"))
            print("CSV", args.output.resolve())
        return 0
    except (DuckDBError, ValueError, OSError, RuntimeError, InvalidOperation, ImportError, SyntaxError, KeyError, TypeError) as exc:
        print(f"无法完成 {args.command}。{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
