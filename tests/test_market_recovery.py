"""在隔离目录验证缓存命中、删除后的补取及历史快照的独立性。"""
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.data import market_panel, research, storage


class Recovery(TestCase):
    def test_recover_and_reuse(self):
        day = date(2026, 1, 6)
        first = day - timedelta(days=1)
        code = "sz.002080"

        def bars(d):
            return [dict(date=d, code=code, open="10", high="10", low="10", close="10",
                         preclose="10", volume="5", tradestatus="1", isST="0", amount="50",
                         pctChg="0", turn="1", peTTM="10", pbMRQ="1", adjustflag="3")]

        with TemporaryDirectory() as tmp, patch("src.data.stock_days.session") as login, \
                patch.object(research, "completed_day", return_value=day):
            root = Path(tmp)
            bs = login.return_value.__enter__.return_value
            bs.query_trade_dates.return_value = [
                dict(calendar_date=f"2026-01-{i:02}", is_trading_day=str(int(i >= 5)))
                for i in range(1, 7)]
            bs.query_daily_history_k_AStock.side_effect = bars
            bs.query_all_stock.return_value = [dict(code=code, code_name="示例", tradeStatus="1")]
            with research.market_session(root=root, count=2) as data:
                self.assertEqual(research.last_price(data, code, day)[1], 10)
            self.assertEqual(bs.query_daily_history_k_AStock.call_count, 2)
            login.reset_mock()
            with research.market_session(root=root, count=2) as data:
                self.assertEqual(research.last_price(data, code, first)[2], 10)
            login.assert_not_called()
            (root / "cache" / "market.duckdb").unlink()
            with research.price_session(root=root) as data:
                days = market_panel.continuous_days(data, [first, day], 1, required=2)
                self.assertEqual(days, (first, day))
            self.assertEqual(bs.query_daily_history_k_AStock.call_count, 2)

    def test_archive_survives_cache_removal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, archive = root / "cache", root / "archive"
            with patch.object(storage, "MARKET_DATA", raw), patch.object(storage, "MARKET_ARCHIVE", archive):
                for relative in ["members/100.json", "bj/200.json", "eastmoney_flow.json.gz"]:
                    f = raw / "2026-12-25" / relative
                    storage.atomic(f, b"first")
                    storage.preserve_history()
                    storage.atomic(f, b"later")
                    storage.preserve_history()
                    f.unlink()
                    self.assertEqual((archive / f.relative_to(raw)).read_bytes(), b"first")
