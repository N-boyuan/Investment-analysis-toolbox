"""合成交易日验证市场看板，测试无需联网。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
from datetime import date, timedelta
from decimal import Decimal as D

from src.contracts import StockDay
from src.data.market_panel import industry_history
from src.features.market_history import market_history, sentiment
from src.reports.strategy_monitor import rolling_closed


def bar(day, code, prev="10", close="10", high=None, st=False):
    p, c = D(prev), D(close)
    return StockDay(day, p, c, code, D(high) if high else max(p,c), min(p,c),
                    p, 100, True, st, D(100000000), 100*(c/p-1), D(3),
                    D(12) if code=="sh.600000" else D(-2), D("0.9"), D(4))


class PanelTests(unittest.TestCase):
    def test_market_before_industry_coverage(self):
        days = [date(2026, 1, 5) + timedelta(i) for i in range(4)]
        sectors = {"sh.600000":"银行"}
        batches = [(d, [bar(d, "sh.600000")]) for d in days]
        classes = {d:sectors for d in days[1:]}
        result = market_history(batches, sectors, classifications=classes)
        self.assertEqual(len(result["rows"]), 4)
        self.assertEqual(result["sectorDays"], list(map(str, days[1:])))
        del classes[days[2]]
        with self.assertRaises(ValueError):
            market_history(batches, sectors, classifications=classes)

    def test_industry_cache(self):
        days=[date(2026,1,5)+timedelta(i) for i in range(3)]
        with TemporaryDirectory() as folder:
            quotes=Mock(root=Path(folder), offline=False, progress=None)
            quotes.store.db.execute.return_value.fetchall.return_value=[("a",),("b",)]
            fetch=quotes.bs.query_stock_industry
            def snapshot(start, group):
                return [dict(code=c,industry=group,updateDate=str(start)) for c in ("a","b")]
            # 返回不完整的一页时不能写入缓存。
            fetch.return_value=snapshot(days[1],"银行")[:1]
            with self.assertRaises(ValueError):
                industry_history(quotes,days)
            self.assertFalse(list(quotes.root.rglob("industry.json.gz")))
            fetch.reset_mock()
            fetch.side_effect=[snapshot(days[1],"银行"),snapshot(days[0],"建材")]
            groups=industry_history(quotes,days)
            self.assertEqual(fetch.call_count,2)
            self.assertEqual(groups[days[0]]["a"],"建材")
            self.assertIs(groups[days[1]],groups[days[2]])
            quotes.offline=True
            self.assertEqual(groups,industry_history(quotes,days))

    def test_market(self):
        sessions = [date(2026,1,1)+timedelta(i) for i in range(23)]
        a, b, c = "sh.600000","sz.300001","sz.002080"
        def batches():
            for d in sessions[:-2]:
                yield d, [bar(d,a),bar(d,b),bar(d,c,st=True)]
            d=sessions[-2]
            yield d,[bar(d,a,close="11"),bar(d,b,close="12"),bar(d,c,close="11",st=True)]
            d=sessions[-1]
            yield d,[bar(d,a,"11","12.1"),bar(d,b,"12","11",high="14.4"),bar(d,c,"11","11",st=True)]

        result = market_history(batches(),{a:"银行"})
        first,second = result["rows"][-2:]
        self.assertEqual(first["limit_up"],2)
        self.assertEqual(first["board1"],2)
        self.assertEqual(second["board2"],1)
        self.assertEqual(second["broken_rate"],50)
        self.assertEqual(second["first_next"],50)
        self.assertEqual(second["sealed_n"],2)
        self.assertEqual(second["chain"],1)
        self.assertEqual(second["height"],2)
        self.assertAlmostEqual(second["up_pct"],100/3)
        self.assertEqual(second["amount"],3)
        self.assertEqual(second["broken_pb"],100)
        self.assertEqual(second["positive_pe_median"],12)
        self.assertEqual(second["ps"],4)
        self.assertEqual(second["trin"],1)
        self.assertNotIn("ma20",result["rows"][18])
        self.assertEqual(result["rows"][4]["amount_ma5"],3)
        self.assertEqual(result["rows"][19]["amount_ma20"],3)
        self.assertNotIn("volume_ratio",result["rows"][4])
        self.assertEqual(result["rows"][5]["volume_ratio"],1)
        self.assertNotIn("ma60",second)
        self.assertEqual(result["industries"][0]["boards"],1)

    def test_industry_membership(self):
        days=[date(2026,1,5)+timedelta(i) for i in range(5)]
        a,b="sh.600000","sz.002080"
        # 股票在第二天调入银行，之后只在当日分类内等权统计。
        groups={d:{a:"银行",b:"建材" if d==days[0] else "银行"} for d in days}
        batches=[(d,[bar(d,a,close="11"),bar(d,b,close="9")]) for d in days]
        data=market_history(batches,groups[days[-1]],classifications=groups)
        bank,=data["industries"]
        self.assertEqual(bank["daily"],[10,0,0,0,0])
        self.assertAlmostEqual(bank["5"],10)
        self.assertIsNone(bank["10"])
        groups[days[2]]={a:"建材",b:"建材"}
        bank,=market_history(batches,groups[days[-1]],classifications=groups)["industries"]
        self.assertIsNone(bank["daily"][2])
        self.assertIsNone(bank["5"])

    def test_sentiment(self):
        point=dict(up_pct=40, ma20=30, net_limit=15, sealed_close=1, fall7=30, trin=1)
        self.assertIsNone(sentiment([point]*59))
        self.assertEqual(sentiment([point]*60),50)
        self.assertGreater(sentiment([point]*59+[dict(point,trin=.4)]),50)

    def test_close_clock(self):
        days=list(range(22))
        profits={d:[] for d in days}
        profits[0]=[.1]
        profits[20]=[-.04,.08,0]
        rows=rolling_closed(days,profits,dict.fromkeys(days,0))
        self.assertNotIn("win20",rows[18])
        self.assertEqual(rows[19]["win20"],100)
        self.assertEqual(rows[20]["n20"],3)
        self.assertAlmostEqual(rows[20]["win20"],100/3)
        self.assertAlmostEqual(rows[20]["mean20"],4/3)
        self.assertEqual(rows[20]["ratio20"],2)
        self.assertNotIn("n60",rows[21])
