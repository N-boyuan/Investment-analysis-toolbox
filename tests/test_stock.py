"""个股命令的报价、公告日、机构去重、单位和缓存契约。测试不访问网络。"""
import argparse
import io
import unittest
from contextlib import redirect_stderr
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.eastmoney import stock_rows
from src.data.storage import cache
from src.data.tencent import parse_quote
from src.features.financial import valuation
from scripts.stock import collect, stock_code

DAY = date(2026, 12, 14)
ANNUAL = dict(period="2025-12-31", published="2026-03-01", profit=100, eps=1, bps=5, roe_pct=20)
QUOTE = dict(price=24, pe_ttm=20)


def prediction(year, eps, profit, org="A", published="2026-11-01"):
    return dict(year=year, eps=eps, profit=profit, org=org, published=published, actual=year == 2025)


class StockTests(unittest.TestCase):
    def test_quote_fields_and_code(self):
        self.assertEqual(stock_code("600519"), "sh.600519")
        self.assertEqual(stock_code("000001"), "sz.000001")
        with self.assertRaises(argparse.ArgumentTypeError):
            stock_code("sz.600519")
        fields = [""] * 56
        fields[1:4] = ["样本", "600519", "14.5"]
        fields[30] = "20261214150100"
        fields[39], fields[46], fields[52], fields[53] = "20", "3", "18", "21"
        text = 'v_sh600519="' + "~".join(fields) + '";'
        q = parse_quote("sh.600519", text)
        self.assertEqual(q["time"], "2026-12-14T15:01:00+08:00")
        self.assertEqual((q["price"], q["pe_ttm"], q["pe_dynamic"], q["pe_static"]), (14.5, 20, 18, 21))
        with self.assertRaises(ValueError):
            parse_quote("sz.000001", text)

    def test_visible_latest_per_institution_and_units(self):
        latest = dict(ANNUAL, period="2026-09-30", published="2026-10-31", bps=6)
        future = dict(latest, published="2026-12-15", bps=8)
        rows = [prediction(2026, 1.2, 110), prediction(2028, 1.331, 172.8),
                prediction(2028, 50, 500, published="2026-10-31"),
                prediction(2028, 10, 200, "B", "2026-12-15"),
                prediction(2028, 11, 300, "C", "2026-05-01"),
                prediction(2028, None, 172.8, "D")]
        r = valuation(QUOTE, [ANNUAL, future, latest], rows, DAY)
        self.assertEqual(r["latest"], latest)
        self.assertEqual((r["years"][3]["eps_count"], r["years"][3]["profit_count"]), (1, 2))
        self.assertAlmostEqual(r["eps_cagr_pct"], 10)
        self.assertAlmostEqual(r["profit_cagr_pct"], 20)
        self.assertAlmostEqual(r["peg"], 2)
        self.assertAlmostEqual(r["forward_pe"], 20)
        self.assertAlmostEqual(r["forward_roe_pct"], 20)
        self.assertIsNone(r["years"][2]["eps"])

    def test_no_peg_for_invalid_inputs(self):
        for pe, eps in [(20, None), (0, 2), (-1, 2), (20, 0.5), (20, 1), (20, -2)]:
            with self.subTest(pe=pe, eps=eps):
                result = valuation(dict(pe_ttm=pe), [ANNUAL], [prediction(2028, eps, 0)], DAY)
                self.assertIsNone(result["peg"])
                self.assertIsNone(result["profit_cagr_pct"])
        self.assertFalse(valuation(QUOTE, [], [], DAY)["years"])

    def test_offline_quote_survives_missing_forecasts(self):
        code = "sh.600519"
        with TemporaryDirectory() as tmp, patch("src.data.eastmoney._stock_rows") as fetch:
            folder = Path(tmp) / "data" / str(DAY)
            cache(folder, "snapshot_" + code, lambda: [dict(code=code, close=24, pe_ttm=20)], False)
            fetch.return_value = [ANNUAL, dict(ANNUAL, published="2026-12-16")]
            self.assertEqual(stock_rows(folder, code, "financials"), [ANNUAL])
            with redirect_stderr(io.StringIO()) as err:
                q, result = collect(code, DAY, root=Path(tmp), offline=True)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(q["price"], 24)
            self.assertEqual(result["annual"], ANNUAL)
            self.assertIsNone(result["peg"])
            self.assertIn("预测不可用", err.getvalue())
