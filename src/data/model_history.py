"""模型用的离线补充行情和申万历史归属。第三方原始文件不写入网站、回测的共享库。"""
import hashlib
import shutil
from urllib.request import Request, urlopen
import pandas as pd

REV = '9000debd4042a5438a97e1b3a323156407213b55'
BASE = f'https://huggingface.co/datasets/qinglengfengbao/ashare-market-base/resolve/{REV}/base/'
SW = 'https://www.swsresearch.com/swindex/pdf/SwClass2021/'
HISTORY = {
    'daily.parquet':'2cb5bdafc18f7c690e1fdb1bcfcf4d342a6dbc73d5c42df64dd21e2ad5f4a363',
    'valuation.parquet':'e94d2590d8d408d99b20cac2add32422325bd459cf553e192a9ba12bbc7c9e63',
    'adj_factor.parquet':'021a6c8ae9f044881f8ff0f70bad4a3f6464f23d04fc3df7aadae55963ef08b8',
}
SW_FILES = ('StockClassifyUse_stock.xls','SwClassCode_2021.xls')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def download(root, *, update_sw=False):
    """显式下载固定历史版本。更新申万文件前校验表结构，按内容保留版本。"""
    root.mkdir(parents=True,exist_ok=True)
    for name,expected in HISTORY.items():
        if (root/name).exists():
            continue
        tmp = root/(name+'.tmp')
        with urlopen(BASE+name,timeout=180) as response, tmp.open('wb') as f:
            shutil.copyfileobj(response,f,1024**2)
        if digest(tmp)!=expected:
            raise ValueError(f'{name} 校验失败')
        tmp.replace(root/name)
    if update_sw or not all((root/f).exists() for f in SW_FILES):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=root) as tmp:
            from pathlib import Path
            stage = Path(tmp)
            for name in SW_FILES:
                request = Request(SW+name,headers={'User-Agent':'Mozilla/5.0'})
                (stage/name).write_bytes(urlopen(request,timeout=60).read())
            membership(stage)
            for name in SW_FILES:
                old=root/name
                if old.exists() and digest(old)!=digest(stage/name):
                    shutil.copyfile(old,root/(digest(old)[:12]+'-'+name))
                (stage/name).replace(old)


def membership(root):
    """按计入日期匹配申万历史，不用最新成分回填。更新日期可能含事后修订。"""
    raw, dictionary = [pd.read_excel(root/name,dtype={'股票代码':str,'行业代码':str}) for name in SW_FILES]
    raw = raw.rename(columns={'股票代码':'symbol','计入日期':'effective','行业代码':'industry'})
    raw['effective'] = pd.to_datetime(raw.effective).dt.normalize()
    raw['code'] = raw.symbol.map(lambda s: ('sh.' if s.startswith('6') else 'sz.')+s)
    if raw.duplicated(['code','effective']).any() or raw.effective.isna().any():
        raise ValueError('申万分类存在不明确的计入日期')
    names = dictionary.set_index('行业代码')['三级行业名称']
    raw['sector'] = raw.industry.map(names)
    # 不认识的历史行业代码不归入同一虚构板块。
    raw.loc[raw.sector.isna(),'industry'] = None
    return raw[['effective','code','industry','sector']].sort_values('effective')


def prepare_history(db,root,first,last):
    """按整日优先使用共享库。缺失日线用独立历史包补充，停牌缺行保留为空。"""
    for name,expected in HISTORY.items():
        if digest(root/name)!=expected:
            raise ValueError(f'历史数据校验失败 {name}')
        file = (root/name).as_posix().replace("'", "''")
        db.execute(f"create temp view {name.split('.')[0]} as from read_parquet('{file}')")
    db.execute("SET threads=4")
    db.execute("SET memory_limit='1150MB'")
    db.execute("""create temp table calendar as select day, records from trade_calendar
                left join (select day,records from snapshots where kind='bars') using(day)
                where trading and day between ? and ?""",[first,last])
    # 检查本地与历史包重叠日期。两者在退市、无成交和个别缺报上可能不完全相同。
    overlap = db.execute("""select count(*),count(*) filter(where abs(d.close-b.close)<0.001
                and abs(d.open-b.open)<0.001 and abs(d.high-b.high)<0.001 and abs(d.low-b.low)<0.001),
                count(*) filter(where v.is_st=b.isST),count(*) filter(where abs(v.turn-b.turn)<0.001)
                from daily_bars b join calendar c on c.day=b.date and c.records is not null
                join daily d on b.date=d.date and substr(b.code,4)=d.stock_code
                join valuation v on v.stock_code=d.stock_code and v.date=d.date
                where b.tradestatus and b.volume>0""").fetchone()
    if overlap[0]<5000 or min(overlap[1:])<overlap[0]*0.99:
        raise ValueError(f'历史重叠区间无法核验 {overlap}')
    # 后复权因子仅用于处理当日除权，前收取前一个报价日收盘；停牌缺行会阻断资格窗口。
    db.execute("""create temp table prices as
        with factors as (select stock_code,ex_date,lag(back_factor) over
             (partition by stock_code order by ex_date)/back_factor as ratio from adj_factor),
        daily_lag as (select *,lag(round(close::double,2)) over
             (partition by stock_code order by date) as prev from daily
             where date between ? - interval 30 day and ? and regexp_matches(stock_code,'^(60|68[89]|00|30)'))
        select d.date::date as date, if(starts_with(d.stock_code,'6'),'sh.','sz.')||d.stock_code as code,
           round(d.open::double,2) o,round(d.high::double,2) h,round(d.low::double,2) l,round(d.close::double,2) c,
           round(prev*coalesce(ratio,1),2) p,d.volume::double v,d.amount::double a,v.turn::double tr,
           d.volume>0 as active,v.is_st::boolean as st
        from daily_lag d join calendar cal on d.date=cal.day and cal.records is null
        join valuation v on v.stock_code=d.stock_code and v.date=d.date
        left join factors f on f.stock_code=d.stock_code and f.ex_date=d.date
        union all
        select b.date,b.code,b.open,b.high,b.low,b.close,b.preclose,b.volume,b.amount,b.turn,b.tradestatus,b.isST
        from daily_bars b join calendar cal on b.date=cal.day and cal.records is not null""",[first,last])
    invalid = db.execute("""select day,count(code),records from calendar left join prices on date=day
        group by day,records having count(code)<4000 or count(code)!=count(distinct code)
        or count(code)!=records""").fetchall()
    if invalid:
        raise ValueError(f'日线缺报或重复 {invalid[:5]}')
    return dict(overlap=overlap,local_days=db.execute('select count(records) from calendar').fetchone()[0])

