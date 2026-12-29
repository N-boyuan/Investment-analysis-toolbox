"""纯合成样本。覆盖阶段归因、收盘信号和两份 HTML，无需网络或行情库。"""
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from skills.板块情绪和标的梯队.scripts import lifecycle as cycle
from skills.个股交易执行.scripts import levels, plan, render
from src.reports import html_report

START = date(2025,1,1)
DAYS = [START + timedelta(days=i) for i in range(40)]


def groups():
    # 第一家公司在 T-5 强势，随后第五家公司涨幅超过它。
    return [{str(c):SimpleNamespace(change_pct=(1. if c==0 else .1) if i<35 else
              (9. if c==4 else .2),amount_cny=100,st=False) for c in range(12)}
            for i in range(40)]


class LifecycleTests(TestCase):
    def test_reference_is_frozen_and_future_changes_do_not_rewrite_history(self):
        data = groups()
        old = cycle.assess(data[:-1],[0]*39,{},DAYS[:-1])
        today = cycle.assess(data,[0]*40,{},DAYS)
        self.assertEqual(today["轨迹"][:-1],old["轨迹"][1:])
        self.assertEqual(today["阶段"],"扩散")
        self.assertEqual(today["前期股"],"0")
        self.assertGreater(today["同伴五日"],today["前期股五日"])
        self.assertEqual(today["冻结日"],str(DAYS[-6]))
        del data[-1]["0"]
        x = cycle.assess(data,[0]*40,{},DAYS)
        self.assertEqual(x["前期股"],"0")
        self.assertIsNone(x["前期股五日"])

    def test_weak_peers_need_concentration_confirmation(self):
        hist = groups()
        for row in hist[-5:]:
            for c,b in row.items():
                b.change_pct = 1 if c=="0" else -.2
        self.assertEqual(cycle.assess(hist,[0]*40,{},DAYS)["阶段"],"强弱分化")
        for row in hist[-5:]:
            row["0"].amount_cny = 500
        self.assertEqual(cycle.assess(hist,[0]*40,{},DAYS)["阶段"],"局部集中")
        hist[-5] = {}
        self.assertEqual(cycle.assess(hist,[0]*40,{},DAYS)["阶段"],"样本不足")

    def test_defense_and_decline(self):
        hist = groups()
        for row in hist[-5:]:
            for b in row.values():
                b.change_pct = -2
        self.assertEqual(cycle.assess(hist,[0]*40,{},DAYS)["阶段"],"退潮")
        self.assertEqual(cycle.assess(hist,[0]*35+[-3]*5,{},DAYS)["阶段"],"相对防御")


def bars():
    return [levels.Bar(d,10,10.2,9.8,10,10,100) for d in DAYS[:30]]+[
        levels.Bar(DAYS[30],10,10.55,10,10.32,10,160),
        levels.Bar(DAYS[31],10.32,10.61,10.17,10.34,10.32,90),
        levels.Bar(DAYS[32],10.32,10.61,10.07,10.12,10.34,90),
        levels.Bar(DAYS[33],10.12,10.14,9.96,10,10.12,110)]


CTX = dict(连续掉队=False,同业可比=False,市场五日=0)
EMPTY = dict(持有=False,失效线=None,股数=None,成本=None)


class ExecutionTests(TestCase):
    def test_same_anchor_and_later_confirmation(self):
        b = bars()
        events = [levels.breakout(b[:n]) for n in range(31,35)]
        self.assertEqual([e["状态"] for e in events],["首次越过","回踩后站稳","回踩区内","跌回原区间"])
        self.assertEqual({e["上沿"] for e in events},{10.2})
        self.assertIsNone(events[0]["首次回踩"])
        self.assertEqual(events[-1]["失守日"],str(DAYS[33]))
        self.assertIsNone(plan.decide(levels.analyse(b[:31]),CTX,EMPTY,False)["可观察区间"])
        x = levels.analyse(b[:32])
        p = plan.decide(x,CTX,EMPTY,False)
        self.assertGreater(p["可观察区间"][0],10.2)
        self.assertIsNone(plan.decide(x,CTX,EMPTY,True)["可观察区间"])
        x["上方压力下沿"] = 10.22
        self.assertIsNone(plan.decide(x,CTX,EMPTY,False)["可观察区间"])
        failed = plan.decide(levels.analyse(b),CTX,EMPTY,False)
        self.assertIsNone(failed["可观察区间"])
        self.assertFalse(failed["确认条件"]["突破日量比达标"])
        self.assertEqual(failed["已失效下沿"],events[0]["下沿"])
        self.assertIsNone(failed["结构下沿"])

    def test_next_open_range_must_intersect_normal_limits(self):
        x = levels.analyse(bars()[:32])
        far = plan.decide(x,CTX,EMPTY,False,(11.,13.))
        self.assertIsNone(far["可观察区间"])
        self.assertTrue(far["提醒"])
        self.assertEqual(plan.decide(x,CTX,EMPTY,False,(10.24,10.29))["可观察区间"],[10.24,10.29])

    def test_cost_does_not_trigger_exit_and_original_stop_has_priority(self):
        x = levels.analyse(bars()[:32])
        held = dict(持有=True,成本=25,股数=100,失效线=None)
        weak = dict(CTX,连续掉队=True)
        a = plan.decide(x,weak,held,False)
        self.assertEqual(a["状态"],"持仓复核")
        self.assertIsNone(a["可观察区间"])
        held["失效线"] = 10.5
        self.assertEqual(plan.decide(x,weak,held,False)["状态"],"复核退出")

    def test_entire_market_must_not_include_stock_in_its_peers(self):
        group = dict(名称="行业",编号="123",名单日="2025-01-01",同伴=set("12345"))
        hist = [{c:SimpleNamespace(change_pct=(-5 if c=="0" else 1)) for c in "012345"} for _ in range(5)]
        result = plan.comparison(hist,"0",group,[0]*5,DAYS[-1])
        self.assertAlmostEqual(result["同伴五日"],(1.01**5-1)*100)
        self.assertTrue(result["连续掉队"])
        del hist[-1]["5"]
        self.assertFalse(plan.comparison(hist,"0",group,[0]*5,DAYS[-1])["同业可比"])

    def test_adjustment_and_interruption(self):
        def bar(close):
            return SimpleNamespace(day=START,open_raw=D(close),high=D(close),low=D(close),
                                   close_raw=D(close),preclose=D(close),volume=100,trading=True)
        self.assertEqual(levels.adjusted([bar(20),bar(10)])[0].c,10.)
        self.assertEqual(len(levels.adjusted([bar(10),None,bar(10)])),1)
        self.assertEqual(levels.adjusted([bar(10),None]),[])
        with self.assertRaises(ValueError):
            levels.analyse(bars()[:30])

    def test_price_level_waits_for_two_following_bars(self):
        b = bars()[:30]+[levels.Bar(DAYS[30],10,12,10,10,10,100)]
        self.assertNotIn((30,12),levels.pivots(b+bars()[:1],"h"))
        self.assertIn((30,12),levels.pivots(b+bars()[:2],"h"))

    def test_report_exposes_gaps_escapes_and_preserves_prior_files(self):
        info = dict(行情日="2025-02-01",请求截止="2025-02-02",代码="sz.000001",简称="<示例>",
                    有效日=32,持仓=EMPTY,离线=True,对照=CTX)
        x = info["指标"] = levels.analyse(bars()[:32])
        info["计划"] = plan.decide(x,CTX,EMPTY,False)
        with TemporaryDirectory() as tmp,patch.object(html_report,"WORKSPACE",Path(tmp)):
            path = render.report(info,bars()[:32])
            note = render.report(dict(info,缺口="停牌"),[])
            self.assertNotEqual(note,path)
            html = path.read_text("utf-8")
            self.assertIn("&lt;示例&gt;",html)
            self.assertIn("核对日期",html)
            self.assertIn("10.21",html)
            self.assertNotIn("<svg",note.read_text("utf-8"))
