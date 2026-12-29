"""补充资料的采集与校验。保留已验证数据和出处，单一来源失败不影响其余证据。"""
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from http.client import HTTPException
from html import unescape
from pathlib import Path
from urllib.request import Request, urlopen

from src.data.storage import CN, atomic

SSE = "https://query.sse.com.cn/commonQuery.do?isPagination=false&sqlId="
ETF = SSE + "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L&STAT_DATE="
OPTIONS = SSE + "COMMON_SSE_ZQPZ_YSP_QQ_SJTJ_MRTJ_CX&tradeDate="
BONDS = ("https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPTA_WEB_TREASURYYIELD"
         "&columns=ALL&sortColumns=SOLAR_DATE&sortTypes=-1&pageSize=120&pageNumber=1&source=WEB&client=WEB")
FUNDS = {"510050": "上证50", "510300": "沪深300", "510500": "中证500", "512100": "中证1000"}


def plain(text):
    """只读取公开页面中的数据字段，不执行其中脚本。"""
    text = re.sub(r"<(style|script).*?</\1>", "", text, flags=re.S | re.I)
    return " ".join(unescape(re.sub("<[^>]+>", " ", text)).split())


def matches(pattern, text):
    found = re.search(pattern, plain(text))
    if not found:
        raise ValueError("页面没有目标日期或字段")
    return [float(n) for n in found.groups()]


def parse(kind, day, text):
    """只接受实际交易日匹配的数据，禁止将网站默认返回的最新记录填到历史日期。"""
    if kind == "pcr":
        rows = json.loads(text)["result"]
        result = {}
        for r in rows:
            if r["TRADE_DATE"] != day or r["SECURITY_CODE"] not in FUNDS:
                continue
            vals = [int(r[k].replace(",", "")) for k in
                    ("PUT_VOLUME", "CALL_VOLUME", "LEAVES_PUT_QTY", "LEAVES_CALL_QTY")]
            if min(vals) < 0 or not vals[1] or not vals[3]:
                continue
            result[r["SECURITY_CODE"]] = vals
        if result:
            return result
    if kind == "etf":
        rows = json.loads(text)["result"]
        result = {r["SEC_CODE"]: float(r["TOT_VOL"]) for r in rows
                  if r["STAT_DATE"] == day and r["SEC_CODE"] in FUNDS}
        if result and min(result.values()) > 0:
            return result
    if kind == "if":
        # 与沪深 300 现货都用收盘价，不能用结算价代替。交割日再按交易日历核对。
        values = {}
        for r in ET.fromstring(text).findall("dailydata"):
            code = r.findtext("instrumentid", "")
            if re.fullmatch(r"IF\d{4}", code) and r.findtext("tradingday") == day.replace("-", ""):
                price = float(r.findtext("closeprice"))
                if price > 0:
                    values[code] = price
        if values:
            return values
    if kind == "hsi":
        records = json.loads(text)["data"]["hkHSI"]["day"]
        rows = sorted((r[0], float(r[2])) for r in records if r[0] <= day)
        if len(rows) >= 61 and rows[-1][0] == day:
            return rows[-81:]
    if kind == "bond":
        # 日期跨时区，保留各国各自日期的原始日终读数，仅用于盘后研究。
        rows = sorted((r["SOLAR_DATE"][:10], r["EMM00166466"], r["EMG00001310"])
                      for r in json.loads(text)["result"]["data"] if r["SOLAR_DATE"][:10] <= day
                      and r.get("EMM00166466") is not None)
        if rows and rows[-1][0] == day:
            return rows[-61:]
    if kind == "hspe":
        pe, pct = matches(day + r".{0,120}?PE · 市盈率 .{0,15}?([\d.]+) 近 10 年百分位 ([\d.]+)%", text)
        if pe > 0 and 0 <= pct <= 100:
            return dict(pe=pe, pct=pct)
    if kind == "gdp":
        cap, gdp, ratio, pct = matches(
            day + r" 总市值 ([\d.]+)万亿 GDP ([\d.]+)万亿 总市值/GDP ([\d.]+)%.{0,180}?最近10年数据上的分位数 ([\d.]+)%", text)
        return dict(cap=cap, gdp=gdp, ratio=ratio, pct=pct)
    if kind == "ape":
        return matches(day + r"，全部A股.*?静态市盈率\(LYR PE\)为([\d.]+)\D", text)[0]
    if kind == "equal":
        cn = date.fromisoformat(day)
        d = f"{cn.year}年{cn.month}月{cn.day}日"
        return matches(d + r".{0,120}?滚动市盈率等权平均 ([\d.]+)", text)[0]
    raise ValueError("指定日期无可用记录")


def requests_for(sessions):
    day = sessions[-1]
    yield "bond", "东方财富 · 中美国债收益率", BONDS, day
    yield "hspe", "百分位 · 沪深300估值", "https://baifenwei.com/index/hs300/", day
    for k, title, slug in [("ape", "沪深静态 PE", "a-pe"), ("gdp", "市值 / GDP", "marketcap-gdp"),
                           ("equal", "等权 PE", "a-ttm-lyr")]:
        yield k, "乐咕乐股 · " + title, "https://legulegu.com/stockdata/" + slug, day
    yield "hsi", "腾讯行情 · 恒生指数", "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=hkHSI,day,,,130,qfq", day
    for delta in (0, 5):
        if len(sessions) <= delta:
            continue
        dt = sessions[-1-delta]
        compact = dt.replace("-", "")
        suffix = "_prev" if delta else ""
        yield "pcr"+suffix, "上交所 · 期权每日统计", OPTIONS+compact, dt
        yield "etf"+suffix, "上交所 · ETF 份额", ETF+dt, dt
        yield "if"+suffix, "中金所 · 股指期货日行情", (
            f"http://www.cffex.com.cn/sj/hqsj/rtj/{compact[:6]}/{compact[6:]}/index.xml"), dt


def supplements(folder: Path, sessions, offline=False, refresh=False):
    """数据日、采集时间、来源和数值一并保存。在线刷新失败只复用同日、同来源快照。"""
    def one(item):
        key, label, url, dt = item
        path = folder / (key + ".json")
        old = None
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf8"))
                if saved["day"] == dt and saved["url"] == url and saved["value"] is not None:
                    old = saved
            except (ValueError, KeyError, TypeError):
                pass
        if old and (offline or not refresh):
            return key, old
        base = dict(label=label, url=url, day=dt)
        if offline:
            return key, dict(base, value=None, issue="无同日离线快照")
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.sse.com.cn/" if "sse.com.cn" in url else url}
        for _ in range(2):
            try:
                with urlopen(Request(url, headers=headers), timeout=14) as response:
                    data = response.read(4_000_000).decode("utf-8-sig")
                value = parse(key.split("_")[0], dt, data)
                result = dict(base, fetched_at=datetime.now(CN).isoformat(timespec="seconds"), value=value)
                atomic(path, json.dumps(result, ensure_ascii=False, allow_nan=False).encode())
                return key, result
            except (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError, AttributeError, ET.ParseError) as exc:
                error = type(exc).__name__
        if old:
            return key, dict(old, issue="刷新失败，复用同日快照")
        return key, dict(base, value=None, issue=f"未通过取数或日期校验 · {error}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(one, requests_for(sessions)))
