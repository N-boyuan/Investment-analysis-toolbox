"""生成布鲁斯三层复盘，默认截至北京时间今天。命令行只输出最终 HTML 路径。"""
import argparse
import json
import sys
from contextlib import redirect_stdout
from datetime import date, datetime
from http.client import HTTPException
from pathlib import Path

from src.data.storage import CN, WORKSPACE, atomic
from src.reports import fund_flow, market_report
from . import SKILL_DIR
from .analysis import compute, market_summary
from .sources import supplements
from .render import render

TARGET = WORKSPACE / "skill_bulusi"
REFERENCES = SKILL_DIR / "references"
FLOW_ERRORS = (OSError, RuntimeError, ValueError, KeyError, HTTPException)


def read_flow(day: date, offline: bool, refresh: bool):
    """分单为可选证据。刷新失败时只允许回退到同一交易日的快照。"""
    try:
        result = fund_flow.generate(day, offline=offline, prefer_cache=not refresh)
        return result.data, ""
    except FLOW_ERRORS:
        if refresh and not offline:
            try:
                return fund_flow.generate(day, offline=True).data, "刷新失败，资金分单使用原交易日快照"
            except FLOW_ERRORS:
                pass
        return None, "分单数据不可用，未以其他日期或涨跌组成交额填补"


def brief(d):
    title, body, watch = market_summary(d)
    n, status = d["verdict"]
    cov = d["coverage"]
    missing = [r["label"] for r in d["sources"].values() if r.get("value") is None]
    missing += [label for k,label in (("money","资金利率"),("offshore","离岸"),("holding","季度持仓"),("expiry","到期日")) if not d["notes"].get(k)]
    gaps = "、".join(dict.fromkeys(missing)) or "自动检查未见缺项"
    return (f"{d['date']} 有效 {cov['included']}/{cov['active']}，结构 {n}/6 {status}。"
            f"{title}。{body}复核：{watch} 待核：{gaps}")


def run(end: date, offline=False, refresh=False, *, summary=False) -> Path:
    """交易日由通用日报确定。所有后续数据和归档路径使用同一个实际交易日。"""
    report = market_report.generate(end, offline=offline, refresh=refresh, with_turnover=True)
    day = report.day.isoformat()
    flow, warning = read_flow(report.day, offline, refresh)
    notes_file = REFERENCES / (day + ".json")
    notes = json.loads(notes_file.read_text(encoding="utf8")) if notes_file.exists() else {}
    data, sessions = compute(report, notes, flow)
    records = supplements(TARGET / "data" / day, sessions, offline, refresh)
    data.update(requested=end.isoformat(), sources=records, warning=warning,
                generated=datetime.now(CN).isoformat(timespec="seconds"))
    out = TARGET / "reports" / day / "大盘环境.html"
    atomic(out, render(data).encode("utf8"))
    if summary:
        print(brief(data))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=datetime.now(CN).date(),
                        help="截至日，默认为北京时间今天。离线时请给出实际交易日。")
    parser.add_argument("--brief", action="store_true", help="另向标准错误输出简短复核摘要")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="仅使用指定交易日的本地快照")
    mode.add_argument("--refresh", action="store_true", help="重新请求市场、分单和扩展数据")
    args = parser.parse_args()
    try:
        # 某些行情 SDK 会打印登录信息，标准输出只交付报告路径。
        with redirect_stdout(sys.stderr):
            path = run(args.date, args.offline, args.refresh, summary=args.brief)
        print(path)
    except (OSError, RuntimeError, ValueError, KeyError, HTTPException) as error:
        parser.exit(1, f"复盘未完成，未发布新文件。{error}\n")


if __name__ == "__main__":
    main()
