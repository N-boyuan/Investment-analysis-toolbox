"""腾讯沪深行情。最新报价按源时间单独保存，不能覆盖 BaoStock 收盘快照。"""
import json
from datetime import datetime
from urllib.request import Request, urlopen

from src.data.storage import CN, atomic
from src.values import number


def parse_quote(code, text):
    """校验市场和证券代码，保留行情时间。PE 顺序为滚动、动态、静态。"""
    symbol = code.replace(".", "")
    prefix = f'v_{symbol}="'
    if not text.startswith(prefix):
        raise ValueError(f"未找到证券 {code}")
    fields = text[len(prefix):].split("~")
    if len(fields) < 54 or fields[2] != code[3:] or (number(fields[3]) or 0) <= 0:
        raise ValueError(f"{code} 缺少有效报价")
    stamp = datetime.strptime(fields[30], "%Y%m%d%H%M%S").replace(tzinfo=CN)
    return dict(code=code, name=fields[1], source="腾讯行情", time=stamp.isoformat(),
                price=number(fields[3]), change_pct=number(fields[32]), pe_ttm=number(fields[39]),
                pb_mrq=number(fields[46]), pe_dynamic=number(fields[52]), pe_static=number(fields[53]))


def latest_quote(root, code):
    """默认每次重新查询报价，缓存用于按行情日期离线复查。"""
    url = "https://qt.gtimg.cn/q=" + code.replace(".", "")
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as response:
        quote = parse_quote(code, response.read().decode("gbk").strip())
    day = quote["time"][:10]
    if day > datetime.now(CN).date().isoformat():
        raise ValueError("报价日期异常")
    path = root / "data" / day / f"tencent_{code}.json"
    atomic(path, json.dumps(quote, ensure_ascii=False, allow_nan=False).encode())
    return quote
