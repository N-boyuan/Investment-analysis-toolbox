"""验证两种入场时点、量价边界、持仓状态恢复和 T+1 成交。"""
from dataclasses import replace
from decimal import Decimal as D
from unittest import TestCase

from src.backtests.replay import replay
from src.backtests.strategy import load_strategy
from tests.test_short_term import candles, example


def pattern(gap=3, *, confirmed=False, first_volume=200, middle_volume=100,
            last_volume=180, tail=()):
    # 前炮 10 -> 11。整理降到 10.80，第二炮涨停收在 11.88。
    prices = [10]*20 + [11] + [10.8]*gap
    volumes = [100]*20 + [first_volume] + [middle_volume]*gap
    if confirmed:
        prices.append(11.88)
        volumes.append(last_volume)
    for price, volume in tail:
        prices.append(price)
        volumes.append(volume)
    return candles(prices, volumes)


class DoubleCannon(TestCase):
    confirmed = load_strategy(example("double_cannon"))
    setup = load_strategy(example("double_cannon_setup"))
    normal = load_strategy(example("double_cannon_normal"))

    def check(self, strategy, bars, expected, held=0, reason=""):
        signal, message = strategy.evaluate(bars, held)
        self.assertEqual(signal.action, expected, message)
        self.assertIn(reason, message)

    def test_normal_requires_two_positive_candles_over_five_percent(self):
        def ordinary(first=10.6, second=10.93):
            # 整理日收于 10.40，后炮收于 10.92 恰好涨 5%。
            return candles([10]*17+[first,10.4,second], [100]*17+[150,100,150])

        bars = ordinary()
        self.assertEqual(self.normal.min_days, 20)
        self.check(self.normal, bars, "buy")
        self.check(self.confirmed, bars, "hold")
        self.check(self.normal, ordinary(first=10.5), "hold")
        self.check(self.normal, ordinary(second=10.92), "hold")
        self.check(self.normal, ordinary(first=10.95), "hold")  # 第二炮未突破前炮
        for i in (-3, -1):
            high_open = list(bars)
            price = bars[i].close_raw + D("0.01")
            high_open[i] = replace(bars[i], open_raw=price, high=price)
            self.check(self.normal, high_open, "hold")
        self.check(self.normal, pattern(confirmed=True), "buy")  # 允许与标准版重叠

    def test_normal_retains_volume_and_t_plus_one_exit(self):
        prices = [10]*17 + [10.6,10.4,11]
        for volumes in ([149,100,150], [150,121,190], [150,100,149]):
            self.check(self.normal, candles(prices,[100]*17+volumes), "hold")
        series = candles(prices+[10.65,10.7], [100]*17+[150,100,150,100,100])
        log = replay(self.normal, series, 19, D(100000), 100, D("0.9"))
        self.assertEqual(log[0]["signal"], "buy")
        self.assertGreater(log[1]["filled_qty"], 0)
        self.assertEqual(log[1]["signal"], "sell")
        self.assertLess(log[2]["filled_qty"], 0)

    def test_entry_day_and_alignment(self):
        for gap in range(1, 7):
            with self.subTest(gap=gap):
                self.check(self.setup, pattern(gap), "buy" if gap==3 else "hold")
                self.check(self.confirmed, pattern(gap, confirmed=True), "buy" if gap<=5 else "hold")
        for strategy, bars in [(self.confirmed, pattern(confirmed=True)), (self.setup, pattern())]:
            self.assertEqual(strategy.min_days, 20)
            self.assertIsNone(strategy.evaluate(bars[-19:])[0])
            high_history = candles([14]*14 + [b.close_raw for b in bars[14:]],
                                   [b.volume for b in bars])
            self.check(strategy, high_history, "hold", reason="MA5")

    def test_volume_and_price_boundaries(self):
        self.check(self.setup, pattern(first_volume=150), "buy")
        self.check(self.setup, pattern(first_volume=149), "hold")
        self.check(self.setup, pattern(middle_volume=160), "buy")
        self.check(self.setup, pattern(middle_volume=161), "hold")
        self.check(self.confirmed, pattern(confirmed=True,last_volume=149), "hold")
        bars = pattern(confirmed=True,last_volume=150)
        # 后炮无需突破整理期上影线，整理最低价恰好触及前炮开盘价允许通过。
        middle = replace(bars[-4], high=D(12), low=D(10))
        self.check(self.confirmed, bars[:-4]+(middle,)+bars[-3:], "buy")
        self.check(self.confirmed, bars[:-4]+(replace(middle,low=D("9.99")),)+bars[-3:], "hold")
        one_price = replace(bars[-1],open_raw=D("11.88"),low=D("11.88"))
        self.check(self.confirmed, bars[:-1]+(one_price,), "hold")

    def test_waiting_exits(self):
        self.check(self.setup, pattern(4), "hold", 1)
        self.check(self.setup, pattern(5), "hold", 2)
        self.check(self.setup, pattern(6), "sell", 3, "超过 2")
        self.check(self.setup, pattern(tail=[(10.8,160)]), "hold", 1)
        self.check(self.setup, pattern(tail=[(10.8,161)]), "sell", 1, "成交量")
        self.check(self.setup, pattern(tail=[(10.25,100)]), "sell", 1, "实体")
        bars = pattern(4)
        self.check(self.setup, bars[:-1]+(replace(bars[-1],low=D("9.99")),), "sell", 1, "最低价")
        # 封板但成交量不足整理均量 1.5 倍，仍按潜伏期大实体规则卖出。
        self.check(self.setup, pattern(confirmed=True,last_volume=149), "sell", 1, "实体")

    def test_confirmation_has_priority_and_locks_the_original_shot(self):
        for gap in (3,4,5):
            held = gap-2
            # 当日超过前炮量八成且实体超过 5%，仍应优先确认后炮。
            self.check(self.setup, pattern(gap,confirmed=True), "hold", held, "确认")
            for age in (1,4,5):
                bars = pattern(gap,confirmed=True,tail=[(11.88,300)]*age)
                expected = "sell" if age==5 else "hold"
                self.check(self.setup, bars, expected, held+age)
                self.check(self.confirmed, bars, expected, age)
        for strategy, offset in [(self.setup,1), (self.confirmed,0)]:
            bars = pattern(confirmed=True,tail=[(11.30,100)])
            self.check(strategy, bars, "sell", offset+1, "中点")
            bars = pattern(confirmed=True,tail=[(11.88,100)]*3+[(11.70,100)])
            self.check(strategy, bars, "sell", offset+4, "MA5")

    def test_t_plus_one_and_suspension(self):
        bars = pattern(confirmed=True, tail=[(11.88,100)]*7)
        halted = replace(bars[-7], trading=False, volume=0)
        bars = bars[:-7]+(halted,)+bars[-6:]
        for strategy, entry in [(self.setup,23),(self.confirmed,24)]:
            # 第二炮次日停牌会阻止确认策略入场，故该策略用无停牌序列。
            series = bars if strategy is self.setup else pattern(confirmed=True, tail=[(11.88,100)]*6)
            log = replay(strategy,series,entry,D(100000),100,D("0.9"))
            self.assertEqual(log[0]["signal"],"buy")
            self.assertGreater(log[1]["filled_qty"],0)
            self.assertEqual(log[-2]["signal"],"sell")
            self.assertLess(log[-1]["filled_qty"],0)
