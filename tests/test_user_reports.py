"""通用报表接口的离线契约。用合成数据核对返回对象与磁盘数据。"""
import json
import unittest
from datetime import date
from http.client import RemoteDisconnected
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data.eastmoney import load_flow
from src.data.storage import cache
from src.reports import fund_flow, market_report


class UserReportTests(unittest.TestCase):
    def test_flow_retries_disconnect_and_replays_without_network(self):
        day = "2026-12-14"
        raw = json.dumps({"data": {"klines": [day + ",1,2,3,4,5"]}}).encode()
        with TemporaryDirectory() as tmp, \
                patch("src.data.eastmoney.urlopen", side_effect=RemoteDisconnected) as request, \
                patch("src.data.eastmoney.shutil.which", return_value="curl"), \
                patch("src.data.eastmoney.subprocess.check_output", return_value=raw) as retry:
            folder = Path(tmp) / day
            packet = load_flow(folder, [day], offline=False)
            self.assertEqual(packet["rows"][day]["main"], 1)
            self.assertEqual(load_flow(folder, [day], offline=True), packet)
            request.assert_called_once()
            retry.assert_called_once()

    def test_flow_data_has_same_keys_as_json(self):
        days = [f"2026-12-{d:02d}" for d in range(7, 12)]
        packet = dict(source="test", fetched_at=days[-1],
                      rows={d: dict.fromkeys(fund_flow.FIELDS, 10) for d in days})
        with TemporaryDirectory() as tmp, patch.object(fund_flow, "load_flow", return_value=packet) as load:
            root = Path(tmp)
            cache(root / "data" / days[-1], "history_sh.000300",
                  lambda: [{"date": d} for d in days], False)
            flow = fund_flow.generate(date.fromisoformat(days[-1]), root=root, offline=True)
            self.assertTrue(load.call_args.kwargs["offline"])
            self.assertEqual(flow.data, json.loads(flow.path.read_text(encoding="utf8")))
            self.assertEqual(flow.data["net_by_sessions"]["5"]["main"], 50)
            self.assertIsNone(flow.data["net_by_sessions"]["20"])

    def test_market_uses_trading_day_and_preserves_missing_history(self):
        day = "2026-12-11"
        code = "sh.600000"
        history = [dict(date=d, close="10", pctChg="1", tradestatus="1")
                   for d in ("2026-12-10", day, "2026-12-14")]
        sample = dict(code=code, date=day, tradestatus="1", pctChg="1", preclose="10",
                      close="10.1", amount="1010", volume="100", isST="0", turn="1",
                      peTTM="10", pbMRQ="1", psTTM="2")
        tables = {"bars": [sample], "universe": [dict(code=code, tradeStatus="1", code_name="样本")],
                  "industry": [], "hs300": [], "zz500": []}
        tables.update({"history_" + c: history for c in market_report.INDEX})
        with TemporaryDirectory() as tmp, patch.object(market_report, "capture_market", return_value=day):
            root = Path(tmp)
            for key, rows in tables.items():
                cache(root / "data" / day, key, lambda: rows, False, required=False)
            result = market_report.generate(date(2026, 12, 13), root=root)
            self.assertEqual(result.day, date.fromisoformat(day))
            self.assertEqual(result.metrics, json.loads(result.path.with_name("metrics.json").read_text("utf8")))
            self.assertEqual(result.stocks[0]["code"], code)
            self.assertNotIn("2026-12-14", result.closes["sh.000300"])
            self.assertIsNone(result.breadth_by_day["2026-12-10"])
            self.assertEqual(result.breadth_by_day[day]["up"], 1)
