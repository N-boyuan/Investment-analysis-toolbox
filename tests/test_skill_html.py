"""用临时工作区检查 HTML 归档及原有终端输出。无需联网或真实行情缓存。"""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from skills.产业链梳理.scripts import mapping
from skills.戴维斯三击.scripts import bridge
from skills.板块情绪和标的梯队.scripts import pulse
from src.reports import html_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        output = patch.object(html_report, "WORKSPACE", Path(folder.name))
        output.start()
        self.addCleanup(output.stop)

    def test_mapping_cli_keeps_markdown_and_generates_html(self):
        stdout, stderr = StringIO(), StringIO()
        with patch("sys.argv", ["mapping.py", "--code", "002896"]), redirect_stdout(stdout), redirect_stderr(stderr):
            mapping.main()
        self.assertTrue(stdout.getvalue().startswith("# "))
        page = Path(stderr.getvalue().strip()).read_text(encoding="utf-8")
        self.assertIn("002896", page)
        self.assertIn('href="https://static.cninfo.com.cn/', page)

    def test_davis_unknown_values_and_repeated_reports(self):
        point = dict(请求日="2025-01-03", 成交日="2025-01-03", 收盘元=10, 滚动PE=None, 隐含滚动EPS元=None)
        data = dict(股票="sh.600000", 期末=point)
        first, second = bridge.save_html(data), bridge.save_html(data)
        self.assertNotEqual(first, second)
        self.assertIn("—", first.read_text(encoding="utf-8"))
        self.assertTrue(second.is_file())

    def test_sector_empty_ranking_and_escaping(self):
        data = dict(行情日="2025-01-03", 口径="<示例>", 前五=[], 收录=5, 参评=0,
                    沪深等权日涨幅=0, 沪深等权五日涨幅=0, 名单日期范围=["2025-01-03"]*2)
        page = pulse.save_html(data).read_text(encoding="utf-8")
        self.assertIn("&lt;示例&gt;", page)
        self.assertIn("没有满足样本要求", page)
        self.assertNotIn("<示例>", page)
        self.assertEqual(json.loads(json.dumps(pulse.compact(data))), data)

    def test_sector_scope_and_top_five(self):
        boards = {k:dict(name=k, codes=["000001"]) for k in ("一级","三级","其他")}
        source = dict(book=dict(boards=boards),groups=dict(sw3=dict(items=[dict(code="三级")])))
        with patch("pathlib.Path.read_text", return_value="window.BOARD_DATA=" + json.dumps(source) + ";"):
            self.assertEqual(list(pulse.industries()), ["三级"])
            with self.assertRaises(ValueError):
                pulse.select_board(pulse.industries(), "一级")
        rows = [dict(代码=str(i),有效数=12,相对前20日倍数=i,五日超额=i,上涨占比=i,
                     日涨幅中位=i,五日跑赢天数=2) for i in range(8)]
        top = pulse.rank_boards(rows)
        self.assertEqual([r["代码"] for r in top],list("76543"))

    def test_sector_streaks_and_missing_day(self):
        records = [dict(代码=str(i),名称="甲",涨停状态=flag,连板=n,板数为下限=partial)
                   for i,(flag,n,partial) in enumerate([("封",1,False),("封",3,False),
                       ("封",2,True),("封",1,True),("炸",0,False),(None,None,False)])]
        totals = pulse.limit_summary(records)
        self.assertEqual((totals["首板数"],totals["连板数"],totals["板数待核"],totals["最高板"]),(1,2,1,3))
        self.assertEqual(len(totals["封板名单"]),4)
        self.assertIsNone(pulse.limit_summary([])["最高板"])
