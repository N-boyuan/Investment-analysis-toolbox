import unittest
import json
from datetime import date
from decimal import Decimal as D
from pathlib import Path
from src.contracts import Daily, Decision, Row
from src.data.report_csv import ReportCSV
from src.data.baostock_cache import BaoStockCache
from src.data.storage import MARKET_DATA
from src.features.breadth import breadth
from src.backtests.engine import run


# 这里使用独立的确定性输入。删除或修改 user 下的研究规则不应破坏底层测试。
def round_trip(ctx):
    if len(ctx.closes) == 1:
        return Decision("skip", None, "no_history")
    weight = D("0.50") if len(ctx.closes) == 2 else D(0)
    return Decision("target", weight, "scheduled_order")


def one_entry(ctx):
    if ctx.held:
        return Decision("hold", None, "unchanged")
    return Decision("target", D("0.50"), "entry")

BARS = tuple(Daily(date(2025, 3, i), D(op), D(cl))
             for i,op,cl in [(3,"10","10"),(4,"10","11"),(5,"12","10"),(6,"9","9")])
REPORTS = Path(__file__).resolve().parents[1] / "workspace" / "market" / "reports"


class Tests(unittest.TestCase):
    def test_two_adapters(self):
        data = MARKET_DATA
        if not all((p/"2026-12-11").exists() for p in [REPORTS, data]):
            self.skipTest("缺少离线样本")
        day = date(2026, 12, 11)
        left = ReportCSV(REPORTS).cross_section(day)
        right = BaoStockCache(data).cross_section(day)
        self.assertEqual(sorted(left, key=lambda r:r.code), list(right))

    def test_against_report(self):
        folder = REPORTS / "2026-12-11"
        if not folder.exists():
            self.skipTest("没有本地日报")
        m = breadth(ReportCSV(REPORTS).cross_section(date(2026,12,11)))
        old = json.loads((folder/"metrics.json").read_text(encoding="utf-8-sig"))["market"]
        for key,value in m.items():
            self.assertAlmostEqual(value, old["trin" if key == "trin_volume" else key])

    def test_one_sided(self):
        self.assertIsNone(breadth((Row("a",D(1),100,D(100)),))["trin_volume"])

    def test_missing_amount(self):
        m = breadth((Row("a",D(1),100,None),Row("b",D(-1),200,D(200))))
        self.assertEqual(m["trin_volume"], 2)
        self.assertIsNone(m["trin_amount"])

    def test_clock(self):
        r = run(BARS, round_trip, D(10000), 100)
        self.assertEqual([a["filled_qty"] for a in r], [0,0,400,-400])
        self.assertEqual(r[-1]["equity"], D(8800))

    def test_injection(self):
        self.assertEqual(run(BARS,one_entry,D(10000),100)[-1]["equity"],D(9500))

    def test_no_lookahead(self):
        changed = BARS[:2]+(Daily(BARS[2].day,D(30),D(30)),)
        def observe(ctx):
            # 在第二天，回调必须恰好只收到 10 和 11 两个收盘价。
            if ctx.day == BARS[1].day:
                self.assertEqual(ctx.closes, (D(10), D(11)))
            return round_trip(ctx)

        result = run(changed, observe, D(10000), 100)
        self.assertEqual(result[:2], run(BARS, observe, D(10000), 100)[:2])
        self.assertEqual(result[2]["status"], "insufficient_cash")
        self.assertEqual((result[2]["cash"], result[2]["held"]), (D(10000), 0))

    def test_invalid_weight(self):
        with self.assertRaises(ValueError):
            Decision("target",D("1.2"),"wrong")

    def test_clock_order(self):
        with self.assertRaises(ValueError):
            run(BARS[::-1],round_trip,D(10000),100)
