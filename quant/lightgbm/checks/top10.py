"""运行 python -m checks.top10，检查存档保护、交易日对齐与预测核算。"""
from pathlib import Path
from types import SimpleNamespace
import re
import tempfile

import numpy as np
import pandas as pd

from engine.top10 import ROOT, COST, archive, measure, read_records, evaluate


def tests():
    days = ['2026-12-25','2026-12-28','2026-12-29','2026-12-30','2026-12-31']
    def bar(p,o,c,low,active=True):
        return SimpleNamespace(p=p,o=o,c=c,l=low,active=active,st=False)
    f = pd.DataFrame([dict(day=days[0],rank=i+1,code=f'sz.{i+1:06d}',name='样本',sector='示例',
                     close=10.,win_estimate=.8,clipped_net_estimate=.01,kind='records',
                     trained_through=days[0]) for i in range(10)])
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root/'records').mkdir()
        path = root/'records'/f'{days[0]}.csv'
        f.to_csv(path,index=False)
        before = path.read_bytes()
        archive(days[0],f.assign(win_estimate=.01),'changed',days[0],root=root)
        assert before==path.read_bytes()
        assert len(read_records(days[0],root))==10

    r = next(f.itertuples(index=False))
    # 周五入选，周一买入并触发止盈。周二停牌，周三开盘跌停，周四实际亏损退出。
    sequence = [bar(10,10,10.5,9.9),bar(0,0,0,0,False),bar(10.5,9.45,9.45,9.45),
                bar(9.45,9.2,9.6,9.1)]
    bars = {(day,code):b for day,b in zip(days[1:],sequence) for code in f.code}
    assert measure(r,[],bars)['status']=='待下一交易日'
    pending = measure(r,days[1:4],bars)
    assert pending['status']=='待卖出' and np.isnan(pending['net']) and np.isnan(pending['d2'])
    np.testing.assert_allclose([pending['d1'],pending['d3']],[.05,-.055])
    result,groups = evaluate(f,days,bars)
    expected = .92*(1-COST/2)/(1+COST/2)-1
    assert result.exit.eq(days[-1]).all() and result.trigger.eq('止盈').all()
    assert groups.iloc[0].complete and groups.iloc[0].win_error_pp==-80
    np.testing.assert_allclose(result.net,expected)
    np.testing.assert_allclose(result.dd,9.2/10.5-1)
    np.testing.assert_allclose(result.low,-.08)
    np.testing.assert_allclose(result.error_pp,100*(expected-.01))
    bars[days[1],r.code]=bar(10,11,11,11)
    assert measure(r,days[1:],bars)['status']=='未买入'
    bars[days[1],r.code]=bar(10,10,10,10)
    bars[days[2],r.code]=bar(5,5,5,5)
    assert measure(r,days[1:3],bars)['cumulative']==0
    del bars[days[2],r.code]
    assert measure(r,days[1:3],bars)['status']=='缺行情'
    assert not evaluate(f,days,bars)[1].iloc[0].complete
    from daily import capture_risk, risk_view
    for path in (ROOT/'v74').glob('*.csv'):
        day = path.stem
        before = path.read_bytes()
        assert capture_risk(day)==path and before==path.read_bytes()
        original = pd.read_csv(ROOT/'records'/path.name)
        risk = pd.read_csv(path)
        assert len(risk)==10+len(risk[risk.original_rank.isna()])
        assert risk.rank74.is_unique and risk.rank74.gt(0).all()
        assert risk[['win','underwater']].ge(0).all().all() and risk[['win','underwater']].le(1).all().all()
        assert risk.gain.ge(0).all() and risk.loss.lt(0).all()
        np.testing.assert_allclose(risk.net,risk.win*risk.gain+(1-risk.win)*risk.loss)
        np.testing.assert_allclose(risk.payoff,risk.gain/(-risk.loss))
        tables = risk_view(ROOT,day,original)
        assert tables.count('<table')==2 and tables.count('浮亏≥5%概率')==2
        for stock in risk.itertuples():
            assert f'{stock.name} {stock.code[3:]}' in tables
    print('PASS saved risk estimates, original ranks, payoff and both daily tables')
    if (ROOT/'index.html').exists():
        html = (ROOT/'index.html').read_text(encoding='utf8')
        assert 'nan%' not in html.lower() and 'bound method' not in html
        for link in re.findall('href="([^"]+)"',html):
            assert (ROOT/link).is_file(),link
    print('PASS archive, horizons, T+1, suspension, price limits, adjustments, calibration and links')


if __name__=='__main__':
    tests()
