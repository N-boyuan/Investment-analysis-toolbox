"""离线检查标的汇总与产业测算边界。"""
from copy import deepcopy
from pathlib import Path
from runpy import run_path
import unittest

from src.features.industry import balance, effective_supply, implied_profit, product


ROOT = Path(__file__).resolve().parents[1]
mapping = run_path(str(ROOT / "skills/产业链梳理/scripts/mapping.py"))


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.topics = mapping["read_topics"](ROOT / "website")

    def test_one_code_multiple_roles(self):
        firms, coverage = mapping["aggregate"](self.topics)
        self.assertEqual(len(coverage), sum(len(t["nodes"]) for t in self.topics.values()))
        self.assertEqual(sum(len(c["roles"]) for c in firms.values()), sum(n for _, n in coverage))
        self.assertGreaterEqual(len(firms["002896"]["roles"]), 2)
        subset = mapping["report"](self.topics, "002896")
        self.assertIn("精密减速器", subset)
        self.assertIn("关节执行器", subset)
        self.assertNotIn("上海瀚讯", subset)

    def test_duplicate_and_wrong_name(self):
        a, b = self.topics["pcb"]["nodes"][:2]
        entry = deepcopy(a["firms"][0])
        a["firms"].append(entry)
        with self.assertRaises(ValueError):
            mapping["aggregate"](self.topics)
        b["firms"].append(a["firms"].pop())
        entry["name"] += "异名"
        with self.assertRaises(ValueError):
            mapping["aggregate"](self.topics)

    def test_missing_firm_does_not_imply_no_exposure(self):
        with self.assertRaises(ValueError):
            mapping["report"](self.topics, "000000")


class IndustryTests(unittest.TestCase):
    def test_capacity_and_gap(self):
        supply = effective_supply(capacity=100, active=.8, utilization=.8, yield_rate=.9, qualified=.7)
        self.assertAlmostEqual(supply, 40.32)
        result = balance(units=50, usage=2, penetration=.6, supply=supply, price=10)
        self.assertAlmostEqual(result["gap"], 19.68)
        self.assertEqual(result["potential_sales"], 600)
        with self.assertRaises(ValueError):
            balance(units=50, usage=2, penetration=60, supply=supply, price=10)

    def test_delivery_limit_and_losses(self):
        self.assertEqual(product(demand=100, share=.5, deliverable=30, price=8, unit_cost=9),
                         dict(volume=30, revenue=240, gross_profit=-30))
        with self.assertRaises(ValueError):
            product(demand=100, share=None, deliverable=30, price=8, unit_cost=9)

    def test_reverse_pe(self):
        case = dict(market_cap=100, annual_return=.1, years=3, exit_pe=25)
        self.assertAlmostEqual(implied_profit(**case, base_profit=2)["required_profit"], 5.324)
        self.assertIsNone(implied_profit(**case, base_profit=-1)["cagr"])
        with self.assertRaises(ValueError):
            implied_profit(**dict(case, exit_pe=0), base_profit=2)
