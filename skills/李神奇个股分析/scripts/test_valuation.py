"""总股本的生效日期、金额单位及情景股价测试。"""
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data.eastmoney import equity_as_of
from .__main__ import PROFIT, valuation


class ValuationTests(unittest.TestCase):
    def test_issued_shares_must_be_effective_and_disclosed(self):
        rows = [
            dict(effective="2026-10-21", published="2026-10-20", shares=110),
            dict(effective="2026-10-18", published="2026-10-22", shares=105),
            dict(effective="2026-09-30", published="2026-10-01", shares=100),
        ]
        with patch("src.data.eastmoney.stock_rows", return_value=rows):
            for day, count in [("2026-10-20", 100), ("2026-10-21", 110), ("2026-10-22", 110)]:
                self.assertEqual(equity_as_of(Path(day), "sz.002080", offline=True)["shares"], count)

    def test_price_uses_current_total_shares_and_units(self):
        period = "2025-12-31"
        m = dict(date="2026-05-10", snapshot=dict(close=20, pe_ttm=10),
                 latest_profit=dict(totalShare=100000000))
        inc = {period: {PROFIT: 400000000}}
        equity = dict(shares=200000000, effective="2026-04-01")
        html = valuation(m, [], inc, period, equity)
        self.assertIn("情景市值（亿元）</th><th>情景股价（元/股）", html)
        self.assertIn("<td>40.00</td><td>20.00</td><td>4.00</td>", html)
        self.assertIn('data-shares="200000000"', html)
        for missing in (None, dict(shares=0)):
            self.assertIn("缺少行情日有效总股本", valuation(m, [], inc, period, missing))
