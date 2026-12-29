"""运行 python -m checks.profiles。用临时账户检验持仓，不污染正式验证。"""
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from engine import factors
from engine.forward import ledger, market_state
from profiles import ACTIVE, REPORT, freeze, load, orders
from engine.holding import SIGNAL
from engine.regime import prepare, make_orders
from engine.ranking import folder


def checks():
    packs = {k:load(k) for k in ACTIVE}
    for key,(info,conf) in packs.items():
        assert info['version']==conf['version'] and folder(info).name==info['version']
        try:
            freeze(key)
        except FileExistsError:
            pass
        else:
            raise AssertionError('已封存目录被覆盖')
    assert [len(x) for x,w in orders([([1]*50,1.),([1]*5,.5),([],0.)],10)]==[10,5,0]
    info = packs['steady'][0]
    market,env,original,start,stop = prepare(info)
    # 取开仓数超过十只的交易日，用不同方案验证相同股票的持仓处理。
    states = env.state.tolist()
    flags = set(packs['steady'][1]['flags'])
    plan = make_orders(market,original,states,flags)
    s = next(i for i in range(start+5,stop) if len(plan[i][0])>10)
    with np.load(folder(info)/'path'/'rolling.npz') as raw:
        codes = raw['codes'][s]
        order = np.argsort(-raw['win'][s],kind='stable')
    historical = folder({k:v for k,v in info.items() if k!='profile'})
    with np.load(historical/'path'/'design.npz') as raw:
        z = raw['z'][factors.HISTORY+s]
        np.testing.assert_array_equal(codes,raw['codes'][factors.HISTORY+s])
    f = pd.DataFrame(z[:,[factors.NAMES.index(k) for k in SIGNAL]],columns=SIGNAL)
    f['code'] = codes
    f['state'] = states[s]
    f = f.iloc[order].reset_index(drop=True)
    state = market_state(market)
    buys = {}
    with TemporaryDirectory() as tmp:
        for key,(info,conf) in packs.items():
            items,w = make_orders(market,orders(original,conf['cap']),states,set(conf['flags']))[s]
            f['weight'],f['selected'] = w,f.code.isin([market.code[j] for j in items])
            dest = Path(tmp)/key
            stats,log = ledger(market,states.copy(),state,{s:f},info,conf,dest)
            assert stats['closed']>0 and log.buy.dropna().eq(market.days[s+1]).all()
            assert log.loc[log.sell.notna(),'sell'].gt(market.days[s+1]).all()
            if conf['exit']=='daily':
                assert list((dest/'holding').glob('*.csv'))
            if key=='steady':
                assert (dest/'legs.csv').exists()
            _,repeated = ledger(market,states.copy(),state,{s:f},info,conf,dest)
            pd.testing.assert_frame_equal(log,repeated)
            buys[key] = set(log.code)
            print('PASS',key,market.days[s],len(items),'candidates',stats['closed'],'closed')
    assert buys['steady']==buys['diversified'] and buys['focused']<buys['diversified']
    for page in REPORT.glob('*.html'):
        html = page.read_text(encoding='utf8')
        assert 'nan%' not in html.lower() and 'bound method' not in html
        for link in re.findall('href="([^"]+)"',html):
            assert (REPORT/link).is_file(),link
    print('PASS freeze protection, account isolation, holding forecasts, execution, links')


if __name__=='__main__':
    checks()
