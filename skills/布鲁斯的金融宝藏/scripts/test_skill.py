"""专用回归测试。与脚本放在一起，删除本 Skill 不影响底层测试。"""
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.reports import fund_flow, market_report
from . import __main__ as app, sources
from .analysis import SIX, basis, market_summary, positions, verdict
from .sources import parse, supplements
from .layers import environment


class TestSummary(unittest.TestCase):
    def sample(self, up, share, change, previous=None):
        market = dict(up_pct=up, down=100-up, n=100, up_amount_all_pct=share,
                      amount_gap_all_pp=None if share is None else share-up,
                      turnover={"ratio_5d": 1.02})
        return dict(market=market, indices={"sh.000300": {"change_pct": change}},
                    index_breadth={"sh.000300": {"up_pct": up}},
                    series={"先前": {"up_pct": 88}, "上日": previous, "本日": market},
                    verdict=verdict(["待定"]*6))

    def test_divergence_and_daily_flow(self):
        d = self.sample(54, 37, -0.68, {"up_pct": 83})
        d["flow"] = {"net_by_sessions": {"1": {"main": -2e8}, "5": {"main": 9e8}}}
        title, summary, _ = market_summary(d)
        self.assertIn("普涨未能延续", title)
        self.assertIn("降至 54.00%", summary)
        self.assertIn("净流出 2.00 亿元", summary)
        self.assertNotIn("净流入", summary)
        self.assertIn("不足以判断", summary)

    def test_missing_values_do_not_become_signals(self):
        d = self.sample(54, None, None)
        title, summary, watch = market_summary(d)
        self.assertNotIn("普涨", title)
        self.assertNotIn("88.00%", summary)
        self.assertNotIn("净流出", summary)
        self.assertIn("数据不足", summary)
        self.assertIn("补齐", watch)

    def test_rally_decline_and_narrow_advance(self):
        strong = self.sample(80, 90, 1)
        strong["verdict"] = verdict(["偏低"]*4 + ["待定"]*2)
        title, summary, watch = market_summary(strong)
        self.assertIn("普涨", title)
        self.assertIn("偏低", summary)
        self.assertIn("维持", watch)
        self.assertIn("普跌", market_summary(self.sample(20, 10, -1))[0])
        self.assertIn("尚未扩散", market_summary(self.sample(40, 70, 1))[0])


class TestSkill(unittest.TestCase):
    def test_uses_actual_day_for_flow_and_report(self):
        """周末请求使用通用日报的实际交易日，读取同日资金并归档。"""
        actual = date(2026, 12, 11)
        with (TemporaryDirectory() as tmp,
              patch.object(market_report, "generate") as market,
              patch.object(fund_flow, "generate") as flow,
              patch.object(app, "TARGET", Path(tmp)),
              patch.object(app, "REFERENCES", Path(tmp)),
              patch.object(app, "compute", return_value=({}, [])) as compute,
              patch.object(app, "supplements", return_value={}),
              patch.object(app, "render", return_value="<html></html>")):
            market.return_value.day = actual
            result = app.run(date(2026, 12, 13))
            flow.assert_called_once_with(actual, offline=False, prefer_cache=True)
            compute.assert_called_once_with(market.return_value, {}, flow.return_value.data)
            self.assertEqual(result.parent.name, actual.isoformat())
            self.assertTrue(result.is_file())

    def test_neutral_not_a_vote(self):
        self.assertEqual(verdict(["中性"] * 6), (6, "各项分歧"))
        self.assertEqual(verdict(["偏低"]*3 + ["待定"]*3)[1], "仅观察，暂不定位")
        self.assertEqual(verdict(["偏高"]*4 + ["偏低", "待定"])[1], "方向一致 · 偏高")

    def test_expiry(self):
        self.assertIsNone(basis(4000,3990,0))
        self.assertAlmostEqual(basis(4000,3990,10),9.125)

    def test_visibility(self):
        record = dict(rule="测试", source="https://example.org", observed="2026-09-30",
                      available="2026-10-31", valid_to="2026-12-11", direction="中性")
        notes = {"positions": {SIX[2]: record}}
        self.assertFalse(positions(notes,"2026-10-30"))
        self.assertTrue(positions(notes,"2026-12-11"))
        self.assertFalse(positions(notes,"2026-12-12"))

    def test_wrong_date(self):
        record = dict(TRADE_DATE="2026-12-11", SECURITY_CODE="510300",
                      PUT_VOLUME="150", CALL_VOLUME="250", LEAVES_PUT_QTY="2,000", LEAVES_CALL_QTY="1,000")
        text = json.dumps(dict(result=[record]))
        self.assertEqual(parse("pcr","2026-12-11",text)["510300"],[150,250,2000,1000])
        with self.assertRaises(ValueError):
            parse("pcr","2026-12-04",text)

    @patch.object(sources, "urlopen")
    def test_offline_does_not_fetch_or_guess(self, http):
        with TemporaryDirectory() as tmp:
            records = supplements(Path(tmp), ["2026-12-11"], offline=True)
            http.assert_not_called()
            values = {k:r["value"] for k,r in records.items()}
            self.assertTrue(all(v is None for v in values.values()))
            summary, cards = environment(dict(notes={}),values)
            self.assertIn("不足",summary)
            self.assertIn("待核",cards)

class InterpretationTests(unittest.TestCase):
    def test_ratio_denominator(self):
        from .render import pcr_cause
        self.assertEqual(pcr_cause(525821,722954,532479,739327),"比值升，认购降幅更大")
        self.assertIn("沽增购减",pcr_cause(3,4,1,6))
        self.assertIn("持平",pcr_cause(2,4,1,2))

    def test_missing_baseline(self):
        from .render import derivatives
        data = dict(pcr={"510300":[1,2,3,4]})
        self.assertIn("暂不比较", derivatives(data,{}))
        data["pcr_prev"]={"510300":[0,2,0,4]}
        self.assertIn("从零增加", derivatives(data,{}))

    def test_nonoverlap(self):
        from .render import flow_blocks
        def calc(*v):
            return flow_blocks({k:dict(main=x*1e8) for k,x in zip(("1","5","20"),v)})
        for part in ("-85.33","-54.41","收窄"):
            self.assertIn(part,calc(-46.47,-264.12,-1544.05))
        self.assertIn("转为净流入",calc(2,-4))
        self.assertEqual(calc(1),"")
