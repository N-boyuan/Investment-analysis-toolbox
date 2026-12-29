"""读取市场日报采集器保存的 BaoStock 日线，复用现有缓存，禁止自动联网。

这里只定义沪深 A 股的本地样本。若以后加入北交所或历史代码变更，
应升级股票池定义，不能悄悄改变旧回测的样本范围。
"""
from datetime import date
from decimal import Decimal
from pathlib import Path

from src.contracts import Row
from .base import A_SHARE, Backend, validate
from .storage import read


class BaoStockCache(Backend):
    """根目录下每个交易日包含 universe.json.gz 和 bars.json.gz。"""

    def __init__(self, root: Path):
        self.root = root

    def cross_section(self, day: date) -> tuple[Row, ...]:
        key = day.isoformat()

        def load(name: str) -> dict:
            records = {}
            for record in read(self.root / key, name):
                code = record["code"]
                if not A_SHARE.fullmatch(code):
                    continue
                if code in records:
                    raise ValueError(f"DUPLICATE: {code}")
                records[code] = record
            return records

        # 必须先确认当日股票池。直接统计接口返回的所有代码可能混入指数。
        pool, bars = load("universe"), load("bars")
        rows = []
        for code, member in sorted(pool.items()):
            if member["tradeStatus"] == "0":
                continue  # 已确认停牌，与数据源漏数分开处理。
            r = bars.get(code)
            if (member["tradeStatus"] != "1" or not r or r["date"] != key
                    or r["tradestatus"] != "1" or r["adjustflag"] != "3"):
                raise ValueError(f"INCOMPLETE_OR_WRONG_BASIS: {code}")
            # 首日没有可比参考价时，不把涨幅填成 0 拉高平盘家数。
            if not r["preclose"] or Decimal(r["preclose"]) <= 0 or not r["pctChg"]:
                continue
            rows.append(Row(code, Decimal(r["pctChg"]), int(r["volume"]),
                            Decimal(r["amount"]) if r["amount"] else None))
        return validate(tuple(rows))
