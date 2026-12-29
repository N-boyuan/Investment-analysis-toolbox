"""只在临时目录渲染合成数据，不依赖当日行情或网络。"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from skills.板块情绪和标的梯队.scripts import evidence, pulse
from src.reports import html_report


class EvidenceTests(TestCase):
    def setUp(self):
        self.day = "2026-06-01"
        self.stock = dict(代码="sz.000001", 名称="示例", 日涨幅=2, 板内超额5=1, 复核线索=["情绪领涨"],
                          涨幅5=3, 涨幅20=4, 成交亿元=1, 连板=None, 板数为下限=False)
        self.board = dict(代码="850001", 名称="示例行业", 梯队={"情绪领涨": self.stock},
                          封板名单=[], 涨停有效数=0, 涨停数=0, 连板数=0, 首板数=0, 板数待核=0,
                          炸板数=0, 晋级有效数=0, 日涨幅=1, 日涨幅中位=1, 五日超额=1, 成交量占大盘=1,
                          上涨占比=70, 有效数=10, 上涨家数=7, 相对前20日倍数=1, 情绪分=80,
                          序号=1, 五日跑赢天数=3, 名单日期=self.day, 成交占全市场=1, 剔除最大成交股涨幅=1)
        self.item = dict(行业代码="850001", 股票代码="000001", 方向="产业", 传导="示例推断 <条件>",
                         跟踪="下期销量", 失效="销量下滑", 依据=[
                             dict(公开时间="2026-06-01 14:58", 标题="行业统计", 事实="示例销量增长 10%",
                                  链接="https://www.stats.gov.cn/test/a.html"),
                             dict(公开时间="2026-04-18", 标题="示例年报", 事实="产品收入占比 40%",
                                  链接="https://static.cninfo.com.cn/test/b.pdf")])

    def select(self, *items):
        return evidence.select(self.day, [self.board], dict(行情日=self.day, 条目=list(items)))

    def test_reject_unsupported_items(self):
        for changes in [{"公开时间": self.day}, {"公开时间": self.day+" 15:01"},
                        {"链接": "https://www.cninfo.com.cn.other.org/a"},
                        {"链接": "https://www.stats.gov.cn/test/a.html#page=2"},
                        {"链接": "https://www.stats.gov.cn/another.html"},
                        {"链接": "javascript:alert(1)"}, {"事实": ""}]:
            bad = deepcopy(self.item)
            bad["依据"][1].update(changes)
            with self.subTest(changes=changes):
                self.assertEqual(self.select(bad)[0], [])
        for changes in [dict(股票代码="002000"), dict(行业代码="000000"), dict(方向="政策"),
                        dict(失效=""), dict(依据=self.item["依据"][:1])]:
            self.assertEqual(self.select(dict(self.item, **changes))[0], [])
        stale = deepcopy(self.item)
        for doc in stale["依据"]:
            doc["公开时间"] = "2025-12-01"
        self.assertEqual(self.select(stale)[0], [])
        with self.assertRaises(ValueError):
            evidence.select(self.day, [self.board], dict(行情日="2026-06-02", 条目=[]))

    def test_scope_and_mixed_results(self):
        self.board["封板名单"] = [dict(代码="sh.600001", 名称="首板", 连板=1),
                                dict(代码="sh.600002", 名称="连板", 连板=2)]
        scope = evidence.plan(self.day, [self.board])["待核查"]["850001"]["标的"]
        self.assertEqual(set(scope), {"000001", "600002"})
        sector = dict(self.item, 股票代码="")
        kept, warnings = self.select(self.item, {}, sector)
        self.assertEqual(kept, [sector, self.item])
        self.assertEqual(len(warnings), 1)

    def test_optional_section_placement(self):
        scan = dict(行情日=self.day, 前五=[self.board], 口径="测试", 名单日期范围=[self.day]*2,
                    收录=1, 参评=1, 沪深等权日涨幅=0, 沪深等权五日涨幅=0, 沪深有效数=100, 沪深上涨数=50)
        detail = dict(self.board, 行情日=self.day, 板块="850001 示例行业", 个股=[self.stock], 沪深名单数=10,
                      口径="测试", 收益={}, 成交占全市场=1, 前三成交占比=1, 剔除最大成交股涨幅=1,
                      站上MA20=[1, 2], 突破前20日=[1, 2], 昨板隔夜中位=None, 昨板日内中位=None,
                      近五日同类排名=[], 无有效行情=[])
        with TemporaryDirectory() as tmp, patch.object(html_report, "WORKSPACE", Path(tmp)):
            for data, after in [(scan, "收盘观察"), (detail, "封板与连板")]:
                for items in [[], [self.item]]:
                    page = pulse.save_html(data, research=dict(行情日=self.day, 条目=items)).read_text("utf-8")
                    if not items:
                        self.assertNotIn("看涨逻辑", page)
                        continue
                    self.assertLess(page.index("<h2>标的梯队"), page.index("<h2>看涨逻辑"))
                    self.assertLess(page.index("<h2>看涨逻辑"), page.index("<h2>"+after))
                    self.assertIn("&lt;条件&gt;", page)
                    self.assertIn('href="https://static.cninfo.com.cn/test/b.pdf"', page)
