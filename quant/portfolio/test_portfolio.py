"""运行 python quant/portfolio/test_portfolio.py。真实数据部分先执行 run.py test。"""
from datetime import date
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _shared.data import CUT, latest, path
from _shared.evaluate import simulate
from portfolio.models import N, OUT, EARLY
from portfolio.rules import market_signal, select


class Rules(unittest.TestCase):
    def test_causal_gate(self):
        m = np.zeros((44,3))
        m[:,0] = .01
        m[:,2] = .5
        m[20:,2] = .7
        m[35:,0] = -.05
        weights = market_signal(m).target
        self.assertEqual(weights.iloc[19],.5)
        self.assertEqual(weights.iloc[25],1)
        self.assertEqual(weights.iloc[40],.5)
        m[28:] = 0.
        np.testing.assert_array_equal(market_signal(m).target[:28],weights[:28])
        m[:,2] = .5
        m[:,0] = 0.
        self.assertEqual(market_signal(m).target.iloc[-1],0)

    def test_vote(self):
        labels = np.arange(20)[None,:]
        scores = {'Kronos':-labels,'AlphaGen':labels,'MASTER':-labels,'HIST':-labels}
        picks,_,votes = select(scores,labels)
        self.assertEqual(votes[0,0],1)
        self.assertEqual(picks['guard'][0,0],0)
        scores['HIST'] = labels
        picks,_,votes = select(scores,labels)
        self.assertEqual(votes[0,0],2)
        self.assertEqual(picks['guard'][0,0],4)

    def test_frozen_position_and_cash(self):
        size = 12
        d = dict(days=np.arange(size),test=np.arange(size)<6,names=['一','二'],codes=['a','b'])
        for key in ['overnight','intraday','raw_open','sell','buy']:
            d[key] = np.ones((size,2))
        d['sell'][6,0] = 0
        choices = np.zeros((size,1),int)
        choices[5] = 1
        w = np.zeros(size)
        w[0] = .5
        w[5] = .5
        _,nav,t = simulate(d,choices,0,allocation=w)
        self.assertEqual(len(t),1)
        self.assertEqual(t.buy_date.iloc[0],1)
        self.assertEqual(t.sell_date.iloc[0],7)
        self.assertEqual(nav.invested.iloc[6],.5)
        s,nav,_ = simulate(d,choices,.001,allocation=np.zeros(size))
        self.assertEqual((s['skipped'],s['trades'],s['total']),(0,0,0))
        with self.assertRaises(ValueError):
            simulate(d,choices,0,allocation=w+1)


@unittest.skipUnless((OUT/'early'/'summary.csv').exists(),'请先完成组合实验')
class Results(unittest.TestCase):
    def test_split_and_replication(self):
        early = json.loads((OUT/'replay_models/training.json').read_text(encoding='utf-8'))
        self.assertLess(early['last_exit'],EARLY)
        self.assertEqual(early['first'],EARLY)
        self.assertLess(early['end'],CUT)
        self.assertGreater(pd.read_csv(OUT/'primary/signals.csv').day.iloc[0],CUT)
        for part in ('primary','early'):
            root = OUT/part
            nav = pd.read_csv(root/'nav.csv')
            result = pd.read_csv(root/'summary.csv').set_index('strategy')
            offsets = pd.read_csv(root/'offsets.csv')
            for key,r in result.iterrows():
                self.assertAlmostEqual(nav[key].iloc[-1]-1,r.total,7)
                self.assertAlmostEqual((nav[key]/nav[key].cummax()-1).min(),r.drawdown,7)
                self.assertAlmostEqual(offsets.loc[offsets.strategy==key,'total'].mean(),r.total,7)
                self.assertTrue(nav[key+'_position'].between(-1e-9,1.000000001).all())
            for method in ('pool','kronos','guard','blend'):
                def targets(label):
                    return offsets.loc[offsets.strategy==method+'_'+label,'mean_target'].to_numpy()
                np.testing.assert_allclose(targets('matched'),targets('timed'))
            s = pd.read_csv(root/'signals.csv').set_index('day')
            trades = pd.read_csv(root/'kronos_timed_trades.csv')
            self.assertTrue((s.loc[trades.signal,'target']>0).all())
            idx = nav.day.to_list()
            for t in trades.itertuples():
                self.assertEqual(idx.index(t.buy_date),idx.index(t.signal)+1)
                if pd.notna(t.sell_date):
                    self.assertGreaterEqual(idx.index(t.sell_date),idx.index(t.buy_date)+5)

    def test_daily_consistency(self):
        with np.load(path(N)) as d:
            recent = latest(N,end=date.fromisoformat(d['days'][-1]))
            historical = market_signal(d['market']).iloc[-1]
            now = market_signal(recent['market_window']).iloc[-1]
            np.testing.assert_allclose(historical,now,atol=1e-6)


if __name__=='__main__':
    unittest.main(verbosity=2)
