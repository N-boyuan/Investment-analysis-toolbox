"""按照市场日报的实际交易日汇总分单净额。"""
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.data.eastmoney import FIELDS, load_flow
from src.data.storage import MARKET, atomic, historical_folder, market_data
from src.data.baostock_api import index_sessions
from src.features.flow import net_by_sessions


@dataclass(frozen=True)
class FlowReport:
    """资金净额与写入文件使用相同的字段和金额单位。"""
    path: Path
    data: dict


def generate(trading_day: date, *, offline=False, prefer_cache=False, root=MARKET) -> FlowReport:
    """按实际交易日生成分单净额。offline 禁止联网，prefer_cache 允许缓存缺失时联网。"""
    day = trading_day.isoformat()
    folder = market_data(root) / day
    sessions = index_sessions(root, day, offline=offline)
    folder = historical_folder(folder)
    cached = prefer_cache and (folder / "eastmoney_flow.json.gz").is_file()
    packet = load_flow(folder, sessions, offline=offline or cached)
    totals = net_by_sessions(packet["rows"], sessions, FIELDS)
    out = root/"reports"/day/"fund_flow.json"
    # JSON 对象只支持字符串键，让内存结果与重新读取文件的结果完全一致。
    data = dict(date=day, source=packet["source"], fetched_at=packet["fetched_at"],
                unit="CNY", net_by_sessions={str(n): value for n, value in totals.items()})
    atomic(out, json.dumps(data, indent=2, allow_nan=False).encode())
    return FlowReport(out, data)
