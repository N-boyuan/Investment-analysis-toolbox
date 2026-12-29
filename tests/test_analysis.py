"""采集和计算模块的回归测试，不调用实时服务，也不依赖用户脚本。"""
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.baostock_api import capture_market
from src.data.storage import read
from src.features.breadth import report_breadth
from src.features.financial import summarize
from src.features.flow import net_by_sessions
from src.features.price import technical, turnover_window


class Cursor:
    """模拟整市场行情接口返回的结果集，校验适配器确实把游标转换为记录。"""
    error_code = "0"
    fields = ["date", "code"]

    def __init__(self, day):
        self.day = day
        self.pending = True

    def next(self):
        previous, self.pending = self.pending, False
        return previous

    def get_row_data(self):
        return [self.day, "sh.600000"]


class AnalysisTests(unittest.TestCase):
    @patch("src.data.baostock_api.session")
    def test_capture_day_and_cache(self, session):
        bs = session.return_value.__enter__.return_value
        days = ["2026-12-" + d for d in ("04", "07", "08", "09", "10", "11")]
        bs.query_trade_dates.return_value = [
            {"calendar_date": d, "is_trading_day": "1"} for d in days]
        bs.query_daily_history_k_AStock.side_effect = Cursor
        for api in (bs.query_all_stock, bs.query_stock_industry,
                    bs.query_hs300_stocks, bs.query_zz500_stocks):
            api.return_value = [{"code": "sh.600000"}]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for _ in range(2):
                actual = capture_market(root, date(2026, 12, 13), [], with_turnover=True)
                self.assertEqual(actual, days[-1])
            self.assertEqual(bs.query_daily_history_k_AStock.call_count, 6)
            for d in days:
                self.assertEqual(read(root / "data" / d, "bars")[0]["date"], d)

    def test_financial_revisions(self):
        def record(period, announced, roe):
            return dict(statDate=period, pubDate=announced, category="profit", roeAvg=roe)
        rows = [record("2024-12-31", "2025-03-31", "0.10"),
                record("2025-12-31", "2026-03-31", "0.12"),
                record("2025-12-31", "2026-05-15", "0.14")]
        _, original, change = summarize(rows, "2026-04-01")
        self.assertEqual(original["roeAvg"], "0.12")
        self.assertAlmostEqual(change, 2.0)
        self.assertAlmostEqual(summarize(rows, "2026-05-15")[2], 4.0)
        self.assertIsNone(summarize(rows, "2025-04-01")[2])

    def test_flow_missing_day(self):
        days = list("abcde")
        rows = {d: {"main": 2} for d in "abde"}
        result = net_by_sessions(rows, days, ["main"])
        self.assertEqual(result, {1: {"main": 2}, 5: None, 20: None})

    def test_turnover_baseline(self):
        days = list("abcdef")
        bars = {d: [dict(date=d, code="one", tradestatus="1", volume=10,
                         amount=200 if d == "f" else 100)] for d in days}
        def ratio():
            return turnover_window(bars, days, "f", bool)["ratio_5d"]
        self.assertEqual(ratio(), 2.0)
        del bars["c"]
        self.assertIsNone(ratio())

    def test_empty_and_flat(self):
        self.assertIsNone(report_breadth([])["trin"])
        flat = report_breadth([dict(change_pct=0, volume=100, amount=100, pe_ttm=None)])
        self.assertEqual(flat["flat"], 1)
        self.assertIsNone(flat["trin_amount"])
        self.assertEqual(flat["up_pct"], 0)

    def test_prices_ignore_future_and_suspensions(self):
        rows = [dict(date=d, close=10, tradestatus="0" if d == "b" else "1", pctChg=0)
                for d in "abc"]
        self.assertEqual(technical(rows, "b"), {})
        self.assertEqual(technical(rows, "a")["observations"], 1)
        self.assertEqual(technical(rows, "c")["observations"], 2)
