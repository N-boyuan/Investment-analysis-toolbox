"""在投资分析根目录执行 python quant/test_daily.py，真实数据检查需要先完成四个工具的 all。"""
import json
import unittest
import numpy as np
import pandas as pd
from _shared.data import HOME, CUT, path, latest, quote_flags
from _shared.evaluate import simulate
from _shared.experiment import rank
from AlphaGen.run import formula


class AccountTests(unittest.TestCase):
    def setUp(self):
        self.d = dict(test=np.arange(9)==0, days=np.arange(9), names=['样本'],codes=['sh.600000'],
                      buy=np.ones((9,1),bool),sell=np.ones((9,1),bool),raw_open=np.ones((9,1)),
                      overnight=np.ones((9,1)),intraday=np.ones((9,1)))
        self.picks = np.zeros((9,1),int)

    def test_t_plus_one_and_costs(self):
        self.d['overnight'][1] = 1.1  # 买入前的涨幅不计
        self.d['intraday'][1] = 1.05
        self.d['overnight'][6] = 1.02
        self.d['intraday'][6] = 0.95  # 卖出后的跌幅不计
        s,_,t = simulate(self.d,self.picks,0.001)
        self.assertEqual((t.buy_date.iloc[0],t.sell_date.iloc[0]),(1,6))
        self.assertAlmostEqual(s['total'],1.05*1.02*.999/1.001-1)

    def test_gaps_and_limits(self):
        self.d['sell'][6] = False
        self.d['intraday'][6] = 0.91
        s,_,t = simulate(self.d,self.picks,0)
        self.assertEqual(t.sell_date.iloc[0],7)
        self.assertAlmostEqual(s['total'],-0.09)
        self.d['buy'][1] = False
        s,_,_ = simulate(self.d,self.picks,0)
        self.assertEqual((s['skipped'],s['total']),(1,0))

    def test_limit_ticks(self):
        codes = np.array(['sh.600001','sz.300001','sh.688001','sz.000002'])
        b,s = quote_flags(np.array([11.06,12.,8.,9.05]),np.array([10.05,10.,10.,10.05]),np.zeros(4),codes)
        self.assertEqual(b.tolist(),[False,False,True,True])
        self.assertEqual(s.tolist(),[True,True,False,False])

    def test_rank_and_time(self):
        x = np.random.default_rng(2).normal(size=(4,8,16,12))
        np.testing.assert_array_equal(rank([[3,3,1]])[0,:2],np.array([5/6,5/6],'f'))
        f = formula(x,[3,0,2,3])
        x[2:] *= -4
        np.testing.assert_array_equal(f[:2],formula(x,[3,0,2,3])[:2])


@unittest.skipUnless(path(200).is_file(),'需要本地真实行情')
class ActualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = dict(np.load(path(200)))

    def test_separation(self):
        d = self.d
        self.assertLess(max(d['exit_day'][d['train']]), CUT)
        self.assertGreater(min(d['days'][d['test']]), CUT)
        self.assertFalse(np.isfinite(d['y'][-6:]).any())
        np.testing.assert_array_equal(d['exit_day'][:-6],d['days'][6:])

    def test_independent_latest(self):
        d = self.d
        from datetime import date
        last = latest(200,end=date.fromisoformat(d['days'][-1]))
        np.testing.assert_array_equal(last['codes'][last['cols'][-1]],d['codes'][d['cols'][-1]])
        for name in ('x','market','candle'):
            np.testing.assert_allclose(last[name][-1],d[name][-1],atol=3e-5,rtol=1e-5)
        np.testing.assert_array_equal(last['sectors'][-1],d['sectors'][-1])

    def test_reconcile(self):
        d = self.d
        for tool in ('AlphaGen','MASTER','Kronos','HIST'):
            folder = HOME/tool/'n200'
            if not (folder/'summary.json').exists():
                self.skipTest('需要全部四个工具的回测')
            j = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            trades = pd.read_csv(folder/'trades.csv')
            nav = pd.read_csv(folder/'nav.csv')
            self.assertEqual(trades.net.count(),j['fields']['trades'])
            # 独立按交易区间复算每笔收益，和回测逐日盯市账户比对。
            for row in trades.dropna(subset=['sell_date']).itertuples():
                b,e = np.searchsorted(d['days'],[row.buy_date,row.sell_date])
                c = np.searchsorted(d['codes'],row.code)
                self.assertEqual(d['days'][b-1],row.signal)
                self.assertGreaterEqual(e-b,5)
                self.assertTrue(d['buy'][b,c] and d['sell'][e,c])
                r = np.prod(d['intraday'][b:e,c],dtype=float)*np.prod(d['overnight'][b+1:e+1,c],dtype=float)
                cost = j['cost_bps']/10000
                self.assertAlmostEqual(row.net,r*(1-cost)/(1+cost)-1,6)
            self.assertAlmostEqual(nav.nav.iloc[-1]-1,j['fields']['total'],7)
            self.assertAlmostEqual((nav.nav/nav.nav.cummax()-1).min(),j['fields']['drawdown'],7)


if __name__=='__main__':
    unittest.main(verbosity=2)
