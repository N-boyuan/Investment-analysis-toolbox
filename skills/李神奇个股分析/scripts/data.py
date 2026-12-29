"""基础快照沿用 src。补采同一股票的公告报表和不复权历史 PE。"""
import json, gzip
from datetime import timedelta
from http.client import HTTPException
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from src.data.baostock_api import session, query, capture_fundamentals
from src.data.eastmoney import equity_as_of, stock_url
from src.data.storage import WORKSPACE, FUNDAMENTALS, atomic
from src.reports.fundamentals import analyze

ROOT = WORKSPACE / 'lishenqi'
TABLES = dict(income='RPT_DMSK_FN_INCOME', balance='RPT_DMSK_FN_BALANCE',
              cash='RPT_DMSK_FN_CASHFLOW', ratios='RPT_F10_FINANCE_MAINFINADATA')


def download(url, path, offline):
    if not offline and not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20) as response:
            raw = response.read()
        if raw.startswith(b'\x1f\x8b'):
            raw = gzip.decompress(raw)
        value = json.loads(raw)
        if not (value.get('result') or value.get('zygcfx')):
            raise ValueError('无有效报表记录')
        atomic(path,raw)
    return json.loads(path.read_text('utf8'))


def fetch(code, end, offline, peer=None):
    day = end if offline else capture_fundamentals(FUNDAMENTALS, end, [code], 10)
    metrics = analyze(FUNDAMENTALS, day, [code], 10)[code]
    key = day.isoformat()
    folder = ROOT/'data'/key/code
    prices = folder/'pe.json'
    if not offline and not prices.exists():
        with session() as bs:
            rows = query(bs.query_history_k_data_plus(code,'date,peTTM,tradestatus',
                         str(day-timedelta(days=1120)),key,frequency='d',adjustflag='3'))
        if rows:
            atomic(prices,json.dumps(rows).encode())
    history = json.loads(prices.read_text()) if prices.exists() else []
    tables, urls = {}, {}
    for category, name in TABLES.items():
        path = folder/(category+'.json')
        url = 'https://datacenter-web.eastmoney.com/api/data/v1/get?' + urlencode(dict(
            reportName=name, columns='ALL',filter=f'(SECURITY_CODE="{code[3:]}")',
            pageSize=32,sortColumns='REPORT_DATE',sortTypes=-1))
        urls[category] = url
        if not path.exists():
            download(url,path,offline)
        # 按实际披露日期截断。供应商可能事后重述，不能作为历史交易信号。
        rows = json.loads(path.read_text('utf8'))
        if isinstance(rows,dict):
            rows=rows['result']['data']
        if not rows or any(r['SECURITY_CODE']!=code[3:] for r in rows):
            raise ValueError('报表为空或代码不匹配')
        tables[category] = {r['REPORT_DATE'][:10]:r for r in sorted(rows,key=lambda r:r.get('NOTICE_DATE') or '')
                            if r.get('NOTICE_DATE') and r['NOTICE_DATE'][:10]<=key and r['REPORT_DATE'][:10]<=key}
    urls['products']='https://emweb.securities.eastmoney.com/PC_HSF10/BusinessAnalysis/PageAjax?code='+code.replace('.','').upper()
    tables['products']=[]
    tables['peer']={}
    try:
        rows=download(urls['products'],folder/'products.json',offline)['zygcfx']
        tables['products']=[r for r in rows if r['SECURITY_CODE']==code[3:] and str(r['MAINOP_TYPE'])=='2'
                            and r['REPORT_DATE'][:10] in tables['income'] and r.get('MBI_RATIO') is not None]
    except (ValueError,KeyError,OSError,TypeError):
        pass
    if peer:
        urls['peer']=urls['income'].replace(code[3:],peer[3:])
        rows=download(urls['peer'],folder/(peer+'.json'),offline)['result']['data']
        tables['peer']={r['REPORT_DATE'][:10]:r for r in rows if r['SECURITY_CODE']==peer[3:]
                        and r.get('NOTICE_DATE') and r['NOTICE_DATE'][:10]<=key}
    # 总股本按交易日选取。增发、回购可能在财报期末之后生效。
    urls['equity'] = stock_url(code, 'equity')
    try:
        tables['equity'] = equity_as_of(FUNDAMENTALS/'data'/key, code, offline=offline)
    except (OSError, HTTPException, KeyError, TypeError, ValueError):
        tables['equity'] = None
    return metrics,tables,history,urls
