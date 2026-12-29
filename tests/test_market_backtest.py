"""在临时目录离线测试收盘选股、变动股票池及 DuckDB 缓存。"""
from contextlib import ExitStack, redirect_stdout
from datetime import date, datetime, timedelta
from decimal import Decimal
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.backtests.__main__ import main
from src.data.stock_days import Quotes
from src.data.storage import DB_DIR, MARKET, MARKET_DATA, WORKSPACE, cache, market_data


class MarketBacktest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.days = [date(2026,1,5)+timedelta(i) for i in range(4)]
        self.data = Quotes(self.stack, self.root, True)
        self.data.store.save_calendar([
            dict(calendar_date=f"2026-01-{i:02}",is_trading_day=str(int(i>=5)))
            for i in range(1,9)])
        self.path = self.root / "外部策略 demo.py"
        self.path.write_text("""from src.backtests.strategy import Signal
NAME = '外部测试'
MIN_DAYS = 1
def decide(bars, held_days):
    if held_days:
        return Signal('sell','离场')
    return Signal('buy' if bars[-1].amount_cny > 10 else 'hold','金额判断')
""",encoding="utf-8")

    def row(self,i,code):
        return dict(date=str(self.days[i]), code=code, open="10",high="11",low="9",close="10",
                    preclose="10",volume="100",amount="1000.15",turn="0.2",pctChg="0",
                    adjustflag="3",tradestatus="1",isST="0")

    def invoke(self, cmd, *args, now=datetime(2026,1,9,10)):
        buf=io.StringIO()
        period = ["--end",str(self.days[-1]),"--days","4"] if cmd=="test" else []
        with redirect_stdout(buf), patch("src.backtests.__main__.Quotes", return_value=self.data), \
                patch("src.backtests.__main__.datetime") as clock:
            clock.now.return_value = now
            rc=main([cmd,str(self.path),"--offline",*period,*args])
        self.assertEqual(rc,0,buf.getvalue())
        return buf.getvalue().splitlines()

    def rows(self,name):
        with (self.root/name).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_changing_pool_and_latest_signals(self):
        a,b="sz.002080","sh.600519"
        for i,d in enumerate(self.days):
            codes = [a] if i==0 else [b] if i==3 else [a,b]
            self.data.store.save([self.row(i,c) for c in codes],day=d)
        summary = self.invoke("test","--output",str(self.root/"all.csv"))
        self.assertIn("策略名称        外部测试", summary)
        self.assertIn("回测区间        2026-01-05 ~ 2026-01-08", summary)
        self.assertIn("交易次数        2 笔", summary)
        self.assertIn("持平次数        2 笔", summary)
        self.assertIn("胜率            0.00%", summary)
        self.assertIn("单笔收益期望    0.00%", summary)
        self.invoke("run","--output",str(self.root/"hits.csv"))
        results=self.rows("all.csv")
        hits = self.rows("hits.csv")
        self.assertEqual([(r["day"],r["code"],r["action"]) for r in hits], [("2026-01-08",b,"buy")])
        self.assertEqual([r["股票名"] for r in results], ["NA", "NA"])
        self.assertEqual([(r["交易id"],r["buy-date"],r["sell-date"]) for r in results],
                         [(a+"-001","2026-01-06","2026-01-07"),(b+"-001","2026-01-07","2026-01-08")])
        self.assertFalse(list(self.root.glob("all_*.csv")))
        self.invoke("test","--code",b,"--days","3","--output",str(self.root/"one.csv"))
        self.assertEqual(self.rows("one.csv"),results[1:])

    def test_latest_signal_clock_and_side(self):
        code = "sz.002080"
        for i in (2, 3):
            self.data.store.save([self.row(i, code)], day=self.days[i])
        self.data.store.save_calendar([dict(calendar_date="2026-01-09", is_trading_day="0")])
        path = self.root / "signals.csv"
        with patch("src.backtests.__main__.backtest", side_effect=AssertionError):
            for now, day in [(datetime(2026,1,8,14,59), "2026-01-07"),
                             (datetime(2026,1,8,15), "2026-01-08"),
                             (datetime(2026,1,9,16), "2026-01-08")]:
                self.invoke("run","--code",code,"--held-days","1","--output",str(path),now=now)
                self.assertEqual([(r["day"],r["action"]) for r in self.rows(path)], [(day,"sell")])
            self.invoke("run","--code",code,"--held-days","0","--output",str(path))
            self.assertEqual(self.rows(path)[0]["action"],"buy")

    def test_no_fills(self):
        for i, day in enumerate(self.days):
            self.data.store.save([dict(self.row(i, "sz.002080"), amount="1")], day=day)
        path = self.root / "empty.csv"
        summary = self.invoke("test","--output",str(path))
        self.assertIn("交易次数        0 笔", summary)
        self.assertIn("胜率            NA", summary)
        self.assertIn("单笔收益期望    NA", summary)
        self.assertEqual(path.read_text(encoding="utf-8-sig").splitlines(),
                         ["交易id,股票名,buy-date,sell-date,buy-price,sell-price,收益率"])
        self.invoke("run","--output",str(path))
        self.assertEqual(path.read_text(encoding="utf-8-sig").splitlines(), ["day,code,name,action,reason"])

    def test_shared_cache_cold_start(self):
        """在空目录模拟首次联网补缺及离线复用，避免修改真实工作区。"""
        self.assertEqual(DB_DIR, WORKSPACE / "cache" / "db")
        self.assertEqual(market_data(MARKET), WORKSPACE / "cache" / "market" / "data")
        self.assertEqual(market_data(self.root), self.root / "data")
        root = self.root / "sandbox"
        db, data = root / DB_DIR.name, root / MARKET_DATA.relative_to(WORKSPACE / "cache")
        days = self.days[:2]
        with patch("src.data.stock_days.CACHE", db), patch("src.data.storage.MARKET_DATA", data):
            with ExitStack() as stack:
                q = Quotes(stack, offline=True)
                self.assertTrue((db / "market.duckdb").is_file())
                with self.assertRaisesRegex(ValueError, "缺少"):
                    q.prepare_market(days)
            cache(data / str(days[0]), "bars", lambda: [self.row(0, "sz.002080")], False)
            with ExitStack() as stack, patch("src.data.stock_days.session") as session, \
                    patch("src.data.stock_days.query", return_value=[self.row(1, "sz.002080")]):
                Quotes(stack).prepare_market(days)
                session.return_value.__enter__.return_value.query_daily_history_k_AStock.assert_called_once_with(
                    str(days[1]))
            with ExitStack() as stack:
                Quotes(stack, offline=True).prepare_market(days)

    def test_partial_is_not_a_market_day(self):
        code = "sz.002080"
        self.data.store.save([self.row(0,code)],code=code)
        with self.assertRaisesRegex(ValueError,"全市场缓存"):
            list(self.data.histories(self.days[:1]))
        self.assertEqual(self.data.single(self.days[:1],code)[0].amount_cny,Decimal("1000.15"))

    def test_atomic_refresh_and_reopen(self):
        code="sz.002080"
        folder=self.root/"data"/str(self.days[0])
        for price in ("10","11"):
            cache(folder,"bars",lambda:[dict(self.row(0,code),close=price)],True)
            self.data.store.db.execute("UPDATE snapshots SET file_mtime=0")
            bar=self.data.single(self.days[:1],code)[0]
            self.assertEqual(bar.close_raw,Decimal(price))
        with self.assertRaises(ValueError):
            self.data.store.save([dict(self.row(0,code),close="")],day=self.days[0])
        self.data.store.db.close()
        with ExitStack() as stack, patch("src.data.stock_days.read",side_effect=AssertionError):
            q=Quotes(stack,self.root,True)
            self.assertEqual(q.single(self.days[:1],code)[0].close_raw,Decimal(11))
            self.assertEqual(q.calendar(self.days[-1],0,days=4)[0],tuple(self.days))

    def test_missing_middle_day(self):
        for i,d in enumerate(self.days):
            rows=[self.row(i,"sh.600519")]
            if i!=1:
                rows.append(self.row(i,"sz.002080"))
            self.data.store.save(rows,day=d)
        from src.backtests.market import spans
        with self.assertRaisesRegex(ValueError, "缺少日线"):
            list(spans(self.data,self.days,0))
