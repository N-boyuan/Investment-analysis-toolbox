"""只用合成日线和临时缓存验证命令、策略及信号到成交的时序。"""
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import patch

from src.backtests.__main__ import main, parser
from src.backtests.replay import replay, summarize, trade_detail, trade_rows, trade_summary
from src.backtests.strategy import Signal, Strategy, load_strategy
from src.contracts import StockDay
from src.data.stock_days import Quotes
from src.data.storage import cache
from src.features.limits import limits


def example(name):
    return str(Path(__file__).resolve().parents[1] / "strategies" / "short_term" / (name+".py"))


def candles(prices, volumes=None):
    values = [D(str(v)) for v in prices]
    result = []
    for i, close in enumerate(values):
        p = values[i-1] if i else close
        result.append(StockDay(date(2026, 1, 1) + timedelta(i), p, close, "sz.002080",
                               max(p, close), min(p, close), p, volumes[i] if volumes else 100, True, False))
    return tuple(result)


class Strategies(unittest.TestCase):
    def test_buy_and_exit(self):
        cases = {
            "relay": candles([10]*7+[11]),
            "breakout": candles([10]*20+[10.2], [100]*20+[150]),
            "pullback": candles([9]*5+[10,10,10,10.4,10,10.5], [100]*9+[80,100]),
            "recovery": candles([10]*5+[11,12.1,12,12.2]),
        }
        for name, bars in cases.items():
            with self.subTest(name=name):
                s = load_strategy(example(name))
                self.assertEqual(s.min_days, len(bars))
                self.assertIsNone(s.evaluate(bars[1:])[0])
                self.assertEqual(s.evaluate(bars)[0].action, "buy")
                self.assertEqual(s.evaluate(bars, 5)[0].action, "sell")
                self.assertEqual(s.evaluate(candles([10]*len(bars)))[0].action, "hold")

    def test_other_patterns(self):
        relay = load_strategy(example("relay"))
        for seq, action in [([10]*6+[11,12.1], "buy"), ([10]*5+[11,12.1,13.31], "hold")]:
            self.assertEqual(relay.evaluate(candles(seq))[0].action, action)
        b = candles([10]*7+[11])
        self.assertEqual(relay.evaluate(b[:-1]+(replace(b[-1], low=D(11), open_raw=D(11)),))[0].action, "hold")
        b = candles([10]*7+[10.5,11.1])
        b = b[:-2]+(replace(b[-2], high=D(11)), b[-1])
        self.assertEqual(load_strategy(example("recovery")).evaluate(b)[0].action, "buy")

    def test_invalid_window_and_limits(self):
        b = candles([10]*7+[11])
        s = load_strategy(example("relay"))
        for fields in [dict(st=True), dict(trading=False), dict(preclose=D("10.01"))]:
            self.assertIsNone(s.evaluate(b[:-1]+(replace(b[-1], **fields),))[0])
        self.assertEqual(limits(replace(b[-1], code="sz.300750"))[1], 12)
        self.assertEqual(limits(replace(b[-1], preclose=D("10.05")))[1], D("11.06"))

    def test_explicit_path_only(self):
        with self.assertRaises(ValueError):
            load_strategy("relay")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["list"])

    def test_separate_commands(self):
        for opts in [["--held-days","1"], ["--held-days","0"], ["--code","002080","--held-days","-1"]]:
            with self.subTest(opts=opts), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["run", example("relay"), *opts])
        for args in [["screen", "x.py"], ["run","x.py","--start","2026-01-01"],
                     ["run","x.py","--end","2026-01-01"], ["run","x.py","--days","1"],
                     ["run","x.py","--cash","1000"], ["test","x.py","--held-days","1"]]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(args)

    def test_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.py"
            path.write_text('NAME="abc"\nMIN_DAYS=0\ndef decide(bars,held_days): pass')
            with self.assertRaises(ValueError):
                load_strategy(str(path))
            path.write_text('NAME="abc"\nMIN_DAYS=2\ndef decide(bars,held_days): return "buy"')
            with self.assertRaises(ValueError):
                load_strategy(str(path)).evaluate(candles([10,10]))


class Execution(unittest.TestCase):
    def play(self, bars):
        def decide(window, held):
            self.assertEqual(len(window), 2)
            self.assertEqual(window[1].day - window[0].day, timedelta(1))
            return Signal("sell" if held else "buy", "test")
        return replay(Strategy("test", 2, decide), bars, 1, D(10000), 100, D("0.5"))

    def test_warmup_and_future(self):
        b = candles([10,10,10.5,10])
        rows = self.play(b)
        self.assertEqual([r["filled_qty"] for r in rows], [0,500,-500])
        self.assertEqual(rows[0]["day"], b[1].day)
        self.assertEqual(rows[:2], self.play(b[:3]))
        self.assertEqual(rows[:2], self.play(candles([10,10,10.5,11]))[:2])
        self.assertEqual(summarize(rows, D(10000))["rate"], D("0.025"))
        self.assertEqual(rows[-1]["next_qty"], 500)

    def test_blocked_orders(self):
        b = candles([10]*6)
        for fields, status in [(dict(trading=False), "unavailable"), (dict(open_raw=D(11), high=D(11)), "limit_up")]:
            rows = self.play(b[:2]+(replace(b[2], **fields),)+b[3:])
            self.assertEqual(rows[1]["status"], status)
            self.assertEqual(rows[1]["cash"], 10000)
            self.assertNotEqual(rows[2]["order_from"], b[1].day)
        rows = self.play(b[:3]+(replace(b[3], open_raw=D(9), low=D(9)),)+b[4:])
        self.assertEqual(rows[2]["status"], "limit_down")
        self.assertEqual(rows[2]["held"], 500)
        self.assertEqual(rows[3]["filled_qty"], -500)
        self.assertEqual(summarize(rows[:3], D(10000))["closed"], 0)
        days = [bar.day for bar in b]
        self.assertEqual(trade_rows(rows[:3], {}, days)[0]["sell-date"], "NA")
        trade = trade_rows(rows, {}, days)[0]
        self.assertEqual(trade["sell-date"], str(b[4].day))
        self.assertEqual(rows[3]["order_from"], b[3].day)
        self.assertNotIn("sell-signal-date", trade)
        with self.assertRaises(ValueError):
            self.play(b[:2]+(None,)+b[3:])

    def test_trade_rows(self):
        rows = self.play(candles([10]*5))
        days = [row["day"] for row in rows]
        self.assertFalse(trade_rows(rows[:1], {}, days))
        trades = trade_rows(rows, {"sz.002080": "中材科技"}, days)
        self.assertEqual([(t["交易id"], t["股票"], t["buy-date"], t["sell-date"]) for t in trades],
                         [(1, "中材科技", "2026-01-03", "2026-01-04"),
                          (2, "中材科技", "2026-01-05", "NA")])

    def test_repeated_trades_and_open_position(self):
        rows = self.play(candles([10,10,11,10,9.5,10,10]))
        trades = trade_rows(rows, {}, [row["day"] for row in rows])
        self.assertEqual([trade_detail(t)["收益率"] for t in trades], ["10.00%", "-5.00%", "NA"])
        self.assertEqual(trade_detail(trades[-1])["sell-price"], "NA")
        self.assertEqual([t["交易id"] for t in trades], [1,2,3])
        summary = trade_summary(trades)
        self.assertIn("交易次数        2 笔", summary)
        self.assertIn("未平仓次数      1 笔", summary)
        self.assertIn("胜率            50.00%", summary)
        self.assertIn("平均盈利率      +10.00%", summary)
        self.assertIn("平均亏损率      -5.00%", summary)
        self.assertIn("盈亏比          2.00", summary)
        self.assertIn("单笔收益期望    +2.50%", summary)
        self.assertEqual(trade_summary(trades[-1:]).count("NA"), 5)

    def test_summary_with_flat_and_one_sided_trades(self):
        def metrics(*rates):
            text = trade_summary([{"收益率": D(r)} for r in rates])
            return dict(line.split(maxsplit=1) for line in text.splitlines() if line)

        mixed = metrics("0.01","0.03","-0.10","0")
        self.assertEqual(mixed["胜率"], "50.00%")
        self.assertEqual(mixed["平均盈利率"], "+2.00%")
        self.assertEqual(mixed["盈亏比"], "0.20")
        self.assertEqual(mixed["单笔收益期望"], "-1.50%")
        for rate, missing in [("0.04","平均亏损率"),("-0.04","平均盈利率")]:
            stats = metrics(rate)
            self.assertEqual(stats[missing], "NA")
            self.assertEqual(stats["盈亏比"], "NA")
        self.assertEqual(metrics("0.00004","-0.00003")["盈亏比"], "1.33")

    def test_t_plus_one_in_both_directions(self):
        # 周五触发买入，周一成交并触发卖出，周二成交。
        days = [date(2026, 12, d) for d in (10, 11, 14, 15)]
        bars = tuple(replace(b, day=d) for b,d in zip(candles([10]*4), days))
        rows = self.play_with_calendar(bars)
        t = trade_rows(rows, {}, days)[0]
        self.assertEqual([t["buy-signal-date"], t["buy-date"], str(rows[2]["order_from"]), t["sell-date"]],
                         ["2026-12-11","2026-12-14","2026-12-14","2026-12-15"])
        for index in (1, 2):
            bad = [r.copy() for r in rows]
            bad[index]["day"] = bad[index]["order_from"]
            with self.assertRaisesRegex(ValueError, "T\\+1"):
                trade_rows(bad, {}, days)
        with self.assertRaisesRegex(ValueError, "T\\+1"):
            trade_rows(self.play_with_calendar(bars[:2] + bars[3:]), {}, days)
        with self.assertRaisesRegex(ValueError, "交易日历"):
            replay(load_strategy(example("relay")), bars[:2] + bars[3:], 1, D(10000), 100, D("0.5"),
                   sessions=days)

    def play_with_calendar(self, bars):
        def decide(window, held):
            return Signal("sell" if held else "buy", "test")
        return replay(Strategy("test", 2, decide), bars, 1, D(10000), 100, D("0.5"))


class Commands(unittest.TestCase):
    def test_offline_cache(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            days = [date(2026, 1, 1) + timedelta(i) for i in range(14)]
            cal = [dict(calendar_date=str(d), is_trading_day=str(int(d.weekday()<5))) for d in days]
            cache(root/"calendar"/"2026", "days", lambda: cal, False)
            dates = [d for d in days if d.weekday()<5]
            q = Quotes(stack, root, True)
            self.assertEqual(q.calendar(days[-1], 7, days=3), (tuple(dates),7))
            self.assertEqual(q.calendar(days[-1], 7, start=dates[-3]), (tuple(dates),7))
            code = "sz.002080"
            for day, b in zip(dates, candles([10]*7+[11,11,11])):
                raw = dict(date=str(day), code=code, adjustflag="3", tradestatus="1", isST="0",
                           open=str(b.open_raw), high=str(b.high), low=str(b.low), close=str(b.close_raw),
                           preclose=str(b.preclose), volume="100")
                folder = root/"data"/str(day)
                cache(folder, "bars", lambda: [raw], False)
                cache(folder, "universe", lambda: [dict(code=code, code_name="test", tradeStatus="1")], False)
            self.assertEqual(q.single(dates,code), next(q.market(dates))[2])
            buf = io.StringIO()
            with patch("src.backtests.__main__.Quotes", return_value=q), redirect_stdout(buf), \
                    patch("src.backtests.__main__.datetime") as clock:
                clock.now.return_value = datetime.combine(dates[7], datetime.min.time()).replace(hour=15)
                for opts in [[], ["--code","002080"]]:
                    self.assertEqual(main(["run",example("relay"),"--offline",*opts]), 0)
                clock.now.return_value = datetime(2026,1,15,10)
                path = root / "daily.csv"
                self.assertEqual(main(["test",example("relay"),"--code","002080","--days","3",
                                       "--end",str(dates[-1]),"--output",str(path),"--offline"]), 0)
            self.assertEqual(buf.getvalue().count("买入 1"), 2)
            self.assertEqual(path.read_text(encoding="utf-8-sig").splitlines(),
                             ["交易id,股票名,buy-date,sell-date,buy-price,sell-price,收益率",
                              f"{code}-001,test,{dates[8]},{dates[9]},11.00,11.00,0.00%"])
            self.assertFalse((root / "daily_trades.csv").exists())
            self.assertIn(f"回测区间        {dates[7]} ~ {dates[9]}", buf.getvalue())
            self.assertIn("交易次数        1 笔", buf.getvalue())
            self.assertIn("单笔收益期望    0.00%", buf.getvalue())
