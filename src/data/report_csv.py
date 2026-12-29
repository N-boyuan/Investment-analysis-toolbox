"""兼容原日报，仅使用 metrics.json 校验日期和有效数，指标全部从 CSV 重算。"""
import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from src.contracts import Row
from .base import Backend, validate


class ReportCSV(Backend):
    """reports 参数指向包含日期子目录的报告根目录。"""

    def __init__(self, reports: Path):
        self.reports = reports

    def cross_section(self, day: date) -> tuple[Row, ...]:
        folder = self.reports / day.isoformat()
        meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
        with (folder / "stocks.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = tuple(Row(r["code"], Decimal(r["change_pct"]), int(r["volume"]),
                             Decimal(r["amount"]) if r["amount"] else None)
                         for r in csv.DictReader(f))
        if meta["date"] != day.isoformat() or meta["coverage"]["included"] != len(rows):
            raise ValueError("SNAPSHOT_MISMATCH")
        return validate(rows)
