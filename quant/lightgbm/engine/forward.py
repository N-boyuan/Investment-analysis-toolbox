"""三套方案收盘后独立存档、逐日模拟和验证。由 daily.py 或 profiles.py daily 调用。"""
from datetime import datetime
from html import escape

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from engine import factors
from engine.dataset import DB, read_bars
from engine.reporting import csv, write_page
from engine.sector_data import today_pool
from engine.top10 import CN, save_once
from engine.execution import Market, COST, quality, decision as allocation, simulate, annual_sharpe
from engine.candidates import predict
from engine.holding import SIGNAL, market_state, state_features, decision
from engine.paths import estimate, candidate_features
from engine.regime import classify_bars, make_orders, split_rule, combine, trade_stats
from engine.ranking import folder, REPORT


def boosters(path,keys):
    return {k:lgb.Booster(model_str=(path/(k+'.txt')).read_text(encoding='utf8')) for k in keys}


def score_pool(root,pool):
    """同一初筛池中，路径盈利估计决定排序，五日评分只参与动态数量判断。"""
    models = boosters(root/'path',['stage1','win','net'])
    rows,z = candidate_features(pool,models.pop('stage1'))
    forecasts = estimate(models,z)
    base = boosters(root,['base_enhanced','base_risk'])
    rows['base_score'],_ = predict({k.removeprefix('base_'):v for k,v in base.items()},z)
    rows['rank'] = pd.Series(forecasts['win']).rank(ascending=False,method='first').astype(int).to_numpy()
    rows['win_estimate'],rows['net_estimate'] = forecasts['win'],forecasts['net']
    for k in SIGNAL+['market_tail']:
        rows[k] = z[:,factors.NAMES.index(k)]
    return rows.sort_values('rank').reset_index(drop=True)


def recent_quality(root,m,records):
    """从封存的历史滚动预测起步，只追加已实际记录且经过 T+6 开盘的截面。"""
    with np.load(root/'rolling.npz') as past:
        scores = list(past['base'][-60:])
        returns = list(past['returns'][-60:])
    for s,frame in sorted(records.items()):
        if s+6>=len(m.days):
            continue
        j = np.array([m.mapping[c] for c in frame.code])
        window = np.s_[s+1:s+7,j]
        valid = (m.active[window] & (m.p[window]>0) & (m.o[window]>0) & (m.c[window]>0)).all(0)
        y = np.full(len(j),np.nan)
        k = j[valid]
        # 首日开盘到第六日开盘，日间按参考前收衔接除权。
        y[valid] = ((m.c[s+1,k]/m.o[s+1,k]) *
                    np.prod(m.c[s+2:s+6,k]/m.p[s+2:s+6,k],axis=0) *
                    (m.o[s+6,k]/m.p[s+6,k])-1)
        returns.append(y)
        scores.append(frame.base_score.to_numpy())
    return quality(np.array(scores[-60:]),np.array(returns[-60:]),5,min(60,len(scores))+5)


def snapshot(root,conf,m,states,records,rows):
    t = len(m.days)-1
    ic = recent_quality(root,m,records)
    k,w = allocation('adaptive',rows.market_ma20.iloc[0],rows.market_tail.iloc[0],ic)
    if conf['cap'] is not None:
        k = min(k,conf['cap'])
    initial = [([],0.)]*t + [([m.mapping[c] for c in rows.code.head(k)],w)]
    picks,weight = make_orders(m,initial,states,set(conf['flags']))[-1]
    f = rows.copy()
    f.insert(0,'day',m.days[t])
    f.insert(1,'strategy',conf['id'])
    f.insert(2,'version',conf['version'])
    f['state'],f['ic'],f['planned'],f['weight'] = states[t],ic,k,weight
    f['selected'] = f.code.isin([m.code[j] for j in picks])
    f['recorded_at'] = datetime.now(CN).isoformat(timespec='seconds')
    return f


def hold_forecast(root,m,state,records,archive):
    """按当日可见的持仓数据推理。已有预测按原值重放，缺跑日的持仓判断标记为事后重建。"""
    models = boosters(root/'hold',['extra','risk'])
    saved,created = {},{}
    for path in sorted(archive.glob('*.csv')):
        if path.stem<=m.days[-1]:
            for r in pd.read_csv(path).itertuples():
                saved[r.day,r.signal,r.code] = (r.extra,r.risk)
    entries = {(s,c):row for s,f in records.items()
               for c,row in zip(f.code,f[SIGNAL].to_numpy(dtype='float32'))}

    def forecast(t,s,code):
        key = m.days[t],m.days[s],code
        if key in saved:
            return saved[key]
        j = m.mapping[code]
        peak = max(0.,float(state[2][s+1:t+1,j].max()/state[4][s+1,j]-1))
        x = state_features(m,state,np.array([t]),np.array([s+1]),np.array([j]),t-s,
                           np.array([peak]),entries[s,code][None,:])
        extra,risk = [float(np.float32(models[k].predict(x,num_threads=1)[0])) for k in ('extra','risk')]
        if not np.isfinite(extra) or not 0<=risk<=1:
            raise ValueError('持仓预测无效')
        created.setdefault(m.days[t],[]).append(dict(day=key[0],signal=key[1],code=code,extra=extra,
                risk=risk,reconstructed=t<len(m.days)-1,recorded_at=datetime.now(CN).isoformat(timespec='seconds')))
        saved[key] = extra,risk
        return extra,risk
    return forecast,created


def ledger(m,states,state,records,info,conf,folder_out):
    """每套策略的买入名单、占用资金和退出判断分别核算。仅让已归档的日期发起买单。"""
    plans = [([],0.)]*len(m.days)
    for t,f in records.items():
        plans[t] = ([m.mapping[c] for c in f.loc[f.selected,'code']],float(f.weight.iloc[0]))
        states[t] = f.state.iloc[0]
    forecast,created = None,{}
    if conf['exit']=='daily':
        forecast,created = hold_forecast(folder(info),m,state,records,folder_out/'holding')
    flags = set(conf['flags'])
    exit_rule = decision(conf['exit'],m,states,flags,forecast)
    _,nav,log = simulate(m,plans,5,COST,exit_rule=exit_rule,split_lots=split_rule(flags),assess_last=True)
    for day,rows in created.items():
        save_once(folder_out/'holding'/f'{day}.csv',pd.DataFrame(rows))
    nav = nav.iloc[min(records):]
    if split_rule(flags) and log.buy.notna().any():
        csv(folder_out/'legs.csv',log)
        log = combine(log)
    csv(folder_out/'nav.csv',nav)
    csv(folder_out/'trades.csv',log)
    done = log.loc[log.status=='closed','net']
    stats = trade_stats(done)
    stats.update(total=nav.nav.iloc[-1]-1,dd=(nav.nav/nav.nav.cummax()-1).min(),
                 sharpe=annual_sharpe(nav.nav),held=int(log.status.eq('open').sum()),
                 signals=len(records),start=nav.day.iloc[0],missing=len(nav)-len(records))
    return stats,log


def run(day,profiles,verify_only=False):
    day = str(day)
    if any(day<info['asof'] for info,_ in profiles.values()):
        raise ValueError('不得使用当前版本回填训练截止日之前的名单')
    files = {k:sorted(p for p in (folder(info,'report')/'signals').glob('*.csv') if p.stem<=day)
             for k,(info,_) in profiles.items()}
    first = min([day]+[p.stem for paths in files.values() for p in paths])
    with duckdb.connect(str(DB),read_only=True) as db:
        n = db.execute("select count(*) from snapshots where kind='bars' and day between ? and ?",[first,day]).fetchone()[0]
    bars,_ = read_bars(day,n+21)
    m = Market.from_bars(bars)
    cal = {d:i for i,d in enumerate(m.days)}
    env = classify_bars(bars)
    if m.days[-1]!=day or env.day.tolist()!=m.days[21:]:
        raise ValueError('验证日期与行情未对齐')
    states = ['']*21+env.state.tolist()
    state = market_state(m)
    pool = None
    summary,sections = [],[]
    for key,(info,conf) in profiles.items():
        dest = folder(info,'report')
        records = {cal[p.stem]:pd.read_csv(p,float_precision='round_trip') for p in files[key]}
        today = cal[day]
        if not verify_only and today not in records:
            if pool is None:
                actual,pool = today_pool(day)
                if actual!=day:
                    raise ValueError('评分日期不一致')
            current = snapshot(folder(info),conf,m,states,records,score_pool(folder(info),pool))
            path = dest/'signals'/f'{day}.csv'
            save_once(path,current)
            records[today] = pd.read_csv(path,float_precision='round_trip')
        if not records:
            continue
        for t,f in records.items():
            if not (len(f)==200 and f.code.is_unique and f['rank'].tolist()==list(range(1,201))
                    and f.day.eq(m.days[t]).all() and f.strategy.eq(key).all() and f.version.eq(info['version']).all()):
                raise ValueError(f'{key} {m.days[t]} 名单异常')
        stats,log = ledger(m,states.copy(),state,records,info,conf,dest)
        f = records.get(today)
        summary.append(dict(strategy=key,name=conf['name'],version=info['version'],day=day,
                            selected=int(f.selected.sum()) if f is not None else None,**stats))
        sections.append(section(conf,day,f,log))
        print(conf['name'],info['version'],'已记录',len(records),'期，平仓',stats['closed'],'笔')
    m.reject.cache_clear()
    if summary:
        report(day,summary,sections)


def section(conf,day,f,log):
    prefix = conf['id']+'/'+conf['version']
    label = conf['name']+' '+conf['version']
    view = f'<h2>{label}</h2><p>{conf["description"]}</p>'
    if f is None:
        view += '<p>本日无新名单。</p>'
    else:
        chosen = f[f.selected]
        status = f'待核对开盘成交的候选 {len(chosen)} 只' if len(chosen) else '暂停新开仓'
        watch = chosen if len(chosen) else f.head(10)
        names = '　'.join(escape(r.name)+' '+r.code[3:] for r in watch.itertuples())
        view += f'<p>{f.state.iloc[0]} · {status} · <a href="{prefix}/signals/{day}.csv">完整归档</a></p>'
        view += f'<details><summary>{"开仓候选" if len(chosen) else "仅观察前十"}</summary><p>{names}</p></details>'
    view += f'<p><a href="{prefix}/trades.csv">逐笔交易</a>　<a href="{prefix}/nav.csv">账户净值</a></p>'
    return '<section>'+view+'</section>'


def report(day,summary,sections):
    def pct(v):
        return f'{v:+.2%}' if pd.notna(v) else '—'
    rows = []
    for r in summary:
        rows.append({'方案':r['name']+' '+r['version'],'新候选':r['selected'] if r['selected'] is not None else '—',
             '未平仓':r['held'],'平仓笔数':r['closed'],'胜率':f"{r['win']:.2%}" if r['closed'] else '—',
             '盈亏比':f"{r['payoff']:.2f}" if pd.notna(r['payoff']) else '—',
             '账户收益':pct(r['total']),'最大回撤':pct(r['dd']),
             '年化夏普':f"{r['sharpe']:.2f}" if pd.notna(r['sharpe']) else '—'})
    csv(REPORT/'summary.csv',pd.DataFrame(summary))
    link = '<a href="annual.html">单独查看年度历史回测</a>' if (REPORT/'annual.html').exists() else ''
    write_page(REPORT/'index.html','每日策略验证',f"""
    <style>body{{max-width:1110px;background:#f6f8fa}}section,table{{background:white}}
    section{{margin:14px 0;padding:8px 20px;border:1px solid #e0e8ec;border-radius:14px}}
    section h2{{margin-top:10px}}summary{{color:#046a66;cursor:pointer}}</style>
    <p>行情截至 {day}　·　<a href="summary.csv">下载汇总</a>　{link}</p>
    <aside>仅统计各版本实际归档以来的模拟账户。信号次日开盘尝试成交，未平仓不计胜率。
    账户各自从 500 万元起步，往返成本 0.10%。无完整交易时胜率留空。</aside>
    <h2>独立账户</h2>{pd.DataFrame(rows).to_html(index=False,border=0)}
    <p>{'　'.join(r['name']+'自 '+r['start']+' 起记录 '+str(r['signals'])+' 期，缺 '+str(r['missing'])+' 期' for r in summary)}</p>
    <p>未运行的交易日不补开新仓。持仓仍按规则检查，漏跑日重建的模型判断在持仓文件中标记。
    新候选尚未扣除整手、可用资金和次日开盘限制。相同排名在三套规则下的成交和持有期可能不同。</p>
    {''.join(sections)}""")
    print(REPORT/'index.html')
