"""三个独立策略包。python profiles.py verify 校验，compare 回测，daily 用本地日线归档验证。"""
import argparse
import json
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from engine.dataset import PROJECT_ROOT, ROOT
from engine.reporting import chart, save_json, write_page
from engine.sector_data import digest, source_info
from engine.ranking import folder, REPORT
from engine.paths import verify as verify_path
from engine.holding import predictions, lookup, decision, SPLIT, WHOLE
from engine.regime import prepare, replay_cases

HOME = ROOT/'strategies'
# 每套方案单独选择生效版本。发布新版本时新建目录，旧版保持不变。
ACTIVE = {'steady':'v1','diversified':'v1','focused':'v1'}
FIELDS = ['closed','win','payoff','total','dd','sharpe']


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def freeze(key):
    """首次从已验证的实验提取模型。每个包独立，文件不跨方案引用。"""
    target = HOME/key/ACTIVE[key]
    if target.exists():
        raise FileExistsError(f'已封存，拒绝覆盖 {target}')
    seeds = {
        'steady': ('稳健分批','v72',None,'confirm',SPLIT,'动态选股，盈利达标后根据强弱分批止盈。'),
        'diversified': ('动态分散','v73',None,'daily',WHOLE,'动态选股，按续持收益和三日风险逐日判断整笔退出。'),
        'focused': ('集中进取','v73_10',10,'daily',WHOLE,'每批最多十只，按续持收益和三日风险逐日判断整笔退出。')}
    name,origin,cap,exit_key,flags,description = seeds[key]
    info = source_info()
    src = folder(info)
    verify_path(info)
    if exit_key=='daily':
        predictions(info)
    previous = pd.read_csv(folder(info,'report')/'risk'/'summary.csv')
    row = previous[previous.period=='full'].set_index('key').loc[origin]
    baseline = row[['first','last','asof','cost',*FIELDS]].to_dict()
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp)/target.name
        stage.mkdir()
        for file in ['training.json','rolling.npz','base_enhanced.txt','base_risk.txt']:
            shutil.copy2(src/file,stage/file)
        shutil.copytree(src/'path',stage/'path',ignore=shutil.ignore_patterns('design.npz'))
        if exit_key=='daily':
            shutil.copytree(src/'hold',stage/'hold')
        save_json(stage/'dataset.json',info)
        save_json(stage/'strategy.json',dict(id=key,name=name,version=target.name,description=description,
                  cap=cap,exit=exit_key,flags=sorted(flags),baseline=baseline,source=origin))
        # 代码备份用于追溯。日行情和庞大的训练矩阵由原有项目管理。
        with ZipFile(stage/'source.zip','w',compression=ZIP_DEFLATED) as archive:
            for source in (ROOT, ROOT/'engine', ROOT/'research'):
                for path in sorted(source.glob('*.py')):
                    archive.write(path,path.relative_to(PROJECT_ROOT).as_posix())
            archive.write(ROOT/'requirements.txt',(ROOT/'requirements.txt').relative_to(PROJECT_ROOT).as_posix())
            for file in ('contracts.py','features/limits.py','backtests/replay.py',
                         'data/model_history.py','data/storage.py','data/stock_days.py'):
                archive.write(PROJECT_ROOT/'src'/file,'src/'+file)
        save_json(stage/'hashes.json',{p.relative_to(stage).as_posix():digest(p)
                                      for p in stage.rglob('*') if p.is_file()})
        stage.rename(target)
    print('封存完成',target)


def load(key):
    root = HOME/key/ACTIVE[key]
    for name,expected in read(root/'hashes.json').items():
        if digest(root/name)!=expected:
            raise ValueError(f'封存文件校验失败 {root/name}')
    info = dict(read(root/'dataset.json'),profile=key,version=root.name)
    conf = read(root/'strategy.json')
    if (conf['id'],conf['version'])!=(key,root.name):
        raise ValueError(f'目录与配置不符 {root}')
    verify_path(info)
    if conf['exit']=='daily':
        predictions(info)
    return info,conf


def orders(original,cap):
    """先限制每批候选数，再执行市场过滤。保留暂停日，不补选被剔除的股票。"""
    return [(items[:cap],weight) for items,weight in original]


def compare(profiles):
    rows,lines,notes = [],[],[]
    for key,(info,conf) in profiles.items():
        prepared = prepare(info)
        market,_,original,_,_ = prepared
        forecast = lookup(predictions(info)[0],market) if conf['exit']=='daily' else None
        cases = {key:(conf['name'],set(conf['flags']))}
        def policy(k,m,states,flags):
            return decision(conf['exit'],m,states,flags,forecast)
        result,_,curves,_ = replay_cases(info,prepared,cases,'annual',policy,
                                         order_sets={key:orders(original,conf['cap'])})
        ref = conf['baseline']
        r = result[result.period=='full'].iloc[0]
        if any(ref[k]!=r[k] for k in ('first','last','asof','cost')):
            raise ValueError('区间或交易费用已变化')
        np.testing.assert_allclose([r[k] for k in FIELDS],[ref[k] for k in FIELDS],
                                   rtol=1e-7,atol=1e-8,err_msg=conf['name']+' 未能复现')
        detail = (folder(info,'detail')/'annual'/key).relative_to(REPORT,walk_up=True).as_posix()
        label = conf['name']+' '+conf['version']
        rows.append({'策略':label,'平仓笔数':f'<a href="{detail}/trades.csv">{r.closed:,}</a>',
                     '胜率':f'{r.win:.2%}','盈亏比':f'{r.payoff:.2f}','账户收益':f'{r.total:+.2%}',
                     '最大回撤':f'{r.dd:.2%}','年化夏普':f'{r.sharpe:.2f}',
                     '明细':f'<a href="{detail}/nav.csv">净值</a>'})
        lines.append((label,['#087667','#2763b5','#bd6020'][len(lines)],curves[key]))
        notes.append(f'<p><b>{label}</b>　{conf["description"]} <a href="{key}/{info["version"]}/annual/summary.csv">分段及成本</a></p>')
        market.reject.cache_clear()
    write_page(REPORT/'annual.html','策略年度回测',f"""
    <p>{ref['first']} 至 {ref['asof']} · 最后信号日 {ref['last']} · 往返成本 {ref['cost']:.2%}</p>
    <aside>共用候选排名和市场过滤。风险高低仅指本段回测中的相对表现。
    回测区间已参与方案选择，未来可能出现更深回撤。</aside>
    <h2>账户对照</h2>{pd.DataFrame(rows).to_html(index=False,escape=False,border=0)}
    <p>每次买入合并分批卖出后计一笔。胜率按净盈利笔数计算。最大回撤按收盘账户净值计算。
    夏普按扣费日收益、零无风险利率及每年 250 个交易日计算，含空仓日。</p>
    {chart(lines).replace('五日模型累计净值','策略账户净值')}
    <h2>交易规则</h2>{''.join(notes)}
    <p>均以 500 万元分五批轮换，收盘判断，次日开盘执行。保留暂停和减仓条件。点击平仓笔数查看成交记录。</p>""")
    print('回测复现通过',REPORT/'annual.html')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','verify','compare','daily'],nargs='?',default='verify')
    parser.add_argument('--strategy',choices=ACTIVE,help='单独封存或校验指定方案')
    args = parser.parse_args()
    if args.strategy and args.mode not in ('freeze','verify'):
        parser.error('--strategy 只用于 freeze 或 verify')
    keys = [args.strategy] if args.strategy else list(ACTIVE)
    if args.mode=='freeze':
        for key in keys:
            freeze(key)
    profiles = {key:load(key) for key in keys}
    for info,conf in profiles.values():
        print('核验通过',info['asof'],conf['name'],conf['version'])
    if args.mode=='compare':
        compare(profiles)
    elif args.mode=='daily':
        from daily import latest
        from engine.forward import run
        day,_ = latest(offline=True,verify_only=True)
        run(day,profiles=profiles)
