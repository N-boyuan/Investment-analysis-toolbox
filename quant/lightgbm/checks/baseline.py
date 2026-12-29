"""核对 V6 时间边界、历史复现、成交顺延、现金守恒和产物链接。"""
import re
import pandas as pd
import numpy as np

from engine.candidates import HORIZONS, COMMON, out, report_dir, ledger_dir
from engine.sector_data import source_info, digest
from src.data.storage import WORKSPACE
from engine.execution import COST,CASH,MODES,quality,decision,simulate,read_predictions,bands


def synthetic():
    x = pd.DataFrame(dict(signal=['T']*5,risk=[.04,.05,.06,.10,.25],
                          score=[.4]*5,ret=[-1e-15,-.05,.01,np.nan,-.12]))
    group = {row['band']:row for row in bands(x) if row['field']=='risk'}
    assert group['<5%']['loss_count']==0
    assert group['5%–10%']['large_loss_rate']==.5
    assert group['10%–15%']['n']==0 and np.isnan(group['10%–15%']['loss_rate'])
    assert group['合计']['loss_rate']==.5 and np.isclose(group['合计']['loss_mean'],-.085)
    class Tape:
        days = ['T','T+1','T+2','T+3']
        code = ['sz.000001']
        c = np.array([[10.],[11.],[9.],[12.]])
        o = c.copy()
        p = np.array([[10.],[10.],[11.],[9.]])
        active = np.ones((4,1),bool)
        def reject(self,t,j,buy):
            if t==2 and not buy:
                return 'limit_down'
    metrics,_,log = simulate(Tape(),[([0],.5)],1,0.)
    assert log.buy.iloc[0]=='T+1' and log.sell.iloc[0]=='T+3'
    assert log.quantity.iloc[0]==250000 and metrics['delayed']==1
    np.testing.assert_allclose(metrics['total'],.05)
    assert decision('adaptive',.34,.01,.1)==(0,0.)
    assert decision('adaptive',.51,.15,.1)==(0,0.)
    assert [decision('adaptive',.6,0.,x)[0] for x in [-.06,-.01,.02,.04,.1]]==[0,50,20,10,5]


def verify():
    info = source_info()
    root = report_dir(info)
    ledgers = ledger_dir(info)
    assert root == WORKSPACE/'models'/'v6'/out(info).name
    assert not ledgers.is_relative_to(root)
    assert not any(root.glob('fixed-*')) and not any(root.glob('rolling-*'))
    assert (root/'index.html').is_file()
    assert not (out(info)/'scores').exists()
    assert not any(p.suffix in ('.html','.csv') for p in out(info).rglob('*'))
    results = pd.read_csv(root/'summary.csv')
    stats = pd.read_csv(root/'outcomes.csv')
    assert len(stats)==192
    for (regime,h,sample,field),g in stats.groupby(['regime','h','sample','field']):
        totals = g[g.band=='合计'].iloc[0]
        partial = g[g.band!='合计']
        for key in ('rows','n','loss_count'):
            assert partial[key].sum()==totals[key]
        if sample=='closed':
            net = pd.read_csv(ledgers/f'{regime}-{h}-adaptive'/'trades.csv').net.dropna().round(10)
        else:
            pred,_ = read_predictions(info,h)
            key = 'returns' if regime=='rolling' else 'fixed_ret'
            net = pd.Series(pred[key][:COMMON].ravel()).dropna().round(10)
        assert totals.n==len(net)
        np.testing.assert_allclose([totals.loss_rate,totals.large_loss_rate,totals.loss_mean],
            [(net<0).mean(),(net<=-.05).mean(),net[net<0].mean()],equal_nan=True)
    assert len(results)==72 and results.days.eq(COMMON).all()
    for h in HORIZONS:
        p,m = read_predictions(info,h)
        for w in m['windows']:
            assert w['last_signal']<w['last_exit']<w['first']<=w['last']
            assert w['stage1_exit']<w['first']
        np.testing.assert_array_equal(p['codes'][:20],p['fixed_codes'][:20])
        np.testing.assert_allclose(p['scores'][:20],p['fixed'][:20])
        assert digest(out(info)/'stage1.txt')==m['stage1']
        for key,sha in m['hashes'].items():
            assert digest(out(info)/f'h{h}_{key}.txt')==sha
        assert np.isfinite(p['scores']).all()
        for t in [48,128,220]:
            ret = p['returns'].copy()
            valid = quality(p['scores'],ret,h,t)
            ret[t-h:]=999
            np.testing.assert_allclose(quality(p['scores'],ret,h,t),valid)
        for mode in MODES:
            for regime in ['fixed','rolling']:
                folder = ledgers/f'{regime}-{h}-{mode}'
                days = pd.read_csv(folder/'signals.csv')
                trades = pd.read_csv(folder/'trades.csv')
                nav = pd.read_csv(folder/'nav.csv')
                row = results[(results.regime==regime)&(results.h==h)&(results['mode']==mode)&(results.cost==COST)].iloc[0]
                assert len(days)==COMMON and days.k.sum()==len(trades)
                calendar = dict(zip(nav.day,nav.index))
                buys = trades[trades.buy.notna()]
                done = buys[buys.sell.notna()]
                assert ((buys.buy.map(calendar)-buys.signal.map(calendar))==1).all()
                assert ((done.sell.map(calendar)-done.buy.map(calendar))==h+done.deferred).all()
                assert (nav.exposure.between(-1e-8,1+1e-8)).all()
                np.testing.assert_allclose(nav.nav.iloc[-1]-1,row.total,atol=1e-7)
                if not row.unclosed:
                    np.testing.assert_allclose((done.paid*done.net).sum()/CASH,row.total,atol=1e-7)
                assert row.closed==len(done) and row.unclosed==len(buys)-len(done)
    for path in (root/'rankings').glob('*/scores.csv'):
        scores = pd.read_csv(path)
        assert not {'selected', 'k', 'weight'} & set(scores.columns)
        ranked = scores.dropna(subset=['rank2'])
        assert ranked.rank2.tolist() == list(range(1, 201))
        assert np.isfinite(ranked[['score', 'risk']].to_numpy()).all()
        assert not (path.parent/'selected.csv').exists()
        assert not (path.parent/'signal.json').exists()
        assert (path.parent/'index.html').is_file()

    for page in root.rglob('index.html'):
        for link in re.findall('href="([^"]+)"',page.read_text(encoding='utf-8')):
            name,_,anchor = link.partition('#')
            target = page.parent/name if name else page
            assert target.is_file(),link
            if anchor:
                assert f'id="{anchor}"' in target.read_text(encoding='utf-8'),link
    print('PASS',len(results),'scenarios, 48 windows, 24 ledgers')


if __name__=='__main__':
    synthetic()
    verify()
