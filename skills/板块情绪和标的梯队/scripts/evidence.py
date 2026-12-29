"""限定研究对象和可引用材料。原文真实性、传导关系和反证由执行 Skill 时核实。"""
from datetime import date, datetime, time, timedelta
from html import escape
import re
from urllib.parse import urlsplit


# 使用发布机构的实际域名。只接受原文，不允许任意 gov.cn 子站或搜索跳转链接。
SOURCES = {
    "公司披露": ("cninfo.com.cn", "sse.com.cn", "szse.cn"),
    "产业数据": ("stats.gov.cn", "customs.gov.cn"),
    "政策文件": ("www.gov.cn", "ndrc.gov.cn", "mof.gov.cn"),
    "产业与政策": ("miit.gov.cn", "mofcom.gov.cn", "nea.gov.cn"),
}


def targets(rows):
    """只取梯队表实际出现的股票。兼任多个角色时只需检索一次。"""
    result = {}
    for row in rows:
        stocks = list(row["梯队"].values()) + [r for r in row["封板名单"] if r["连板"] >= 2]
        result[row["代码"]] = {"行业": row["名称"], "标的": {
            r["代码"][-6:]: r["名称"] or "" for r in stocks}}
    return result


def plan(day, rows):
    """生成当次查证范围。检索任务交给 Skill，普通量化命令无需外网检索。"""
    return {"行情日": day, "截止": day + " 15:00 北京时间", "待核查": targets(rows),
            "固定来源": SOURCES, "检索方向": ["产销量、价格与库存", "政策生效范围及执行量",
                                        "分部收入、毛利、订单交付", "澄清、取消、降价及减值"]}


def source_info(source, cutoff):
    if not isinstance(source, dict):
        raise ValueError("来源须为对象")
    when, title, url, fact = fields(source, "公开时间", "标题", "链接", "事实")
    # 未披露具体时刻时，以当日结束为界，避免将收盘后公告写入当日复盘。
    stamp = (datetime.combine(date.fromisoformat(when), time.max) if len(when) == 10
             else datetime.strptime(when, "%Y-%m-%d %H:%M"))
    if stamp > cutoff:
        raise ValueError("资料晚于收盘或当日缺公开时刻")
    link = urlsplit(url)
    host = link.hostname or ""
    kind = next((k for k, domains in SOURCES.items() for d in domains
                 if host == d or host.endswith("." + d)), None)
    if (not kind or host == "sousuo.www.gov.cn" or link.scheme != "https" or link.netloc.lower() != host
            or not link.path.strip("/") or "\\" in url or any(c.isspace() for c in url)):
        raise ValueError("需要固定来源的 HTTPS 原文链接")
    return kind, stamp, title, url, fact


def fields(item, *keys):
    values = [item.get(k) for k in keys]
    if not all(isinstance(v, str) and v.strip() and v == v.strip() for v in values):
        raise ValueError("缺少有效字段 " + "、".join(keys))
    return values


def select(day, rows, packet):
    """对对象、日期与来源做硬校验。单条无效不影响其他板块或定量报告。"""
    if not isinstance(packet, dict) or packet.get("行情日") != day or not isinstance(packet.get("条目"), list):
        raise ValueError("研究文件须包含与报告一致的行情日和条目列表")
    scope = targets(rows)
    cutoff = datetime.combine(date.fromisoformat(day), time(15))
    accepted, rejected = {}, []
    for i, item in enumerate(packet["条目"], 1):
        try:
            if not isinstance(item, dict):
                raise ValueError("条目须为对象")
            sector, theme = fields(item, "行业代码", "方向")
            fields(item, "传导", "跟踪", "失效")
            stock = item.get("股票代码", "")
            if sector not in scope or not isinstance(stock, str) or (stock and stock not in scope[sector]["标的"]):
                raise ValueError("超出本次梯队范围")
            if theme not in ("产业", "基本面", "政策"):
                raise ValueError("方向无效")
            sources = item.get("依据")
            if not isinstance(sources, list) or len(sources) != 2:
                raise ValueError("请提供两份经核实的独立原文")
            docs = [source_info(s, cutoff) for s in sources]
            kinds = {d[0] for d in docs}
            titles = {d[2] for d in docs}
            links = {d[3].split("#")[0] for d in docs}
            facts = {d[4] for d in docs}
            if min(len(titles), len(links), len(facts)) < 2:
                raise ValueError("重复材料")
            # 单位因行业而异。这里只拦截无数字的表述，比较基准、单位及经济意义需回原文复核。
            if not any(re.search(r"\d", fact) for fact in facts):
                raise ValueError("缺少可量化的事实")
            if max(d[1] for d in docs).date() < cutoff.date() - timedelta(days=90):
                raise ValueError("缺少近 90 日新信息")
            if (stock or theme == "基本面") and "公司披露" not in kinds:
                raise ValueError("个股或基本面缺少公司披露")
            if theme == "政策" and not kinds.intersection({"政策文件", "产业与政策"}):
                raise ValueError("缺少政策原文")
            if kinds == {"政策文件"}:
                raise ValueError("政策文件缺少经营或行业印证")
            key = (sector, bool(stock))
            if key in accepted:
                raise ValueError("同一行业已保留同类条目，请优先选择证据最充分的一条")
            accepted[key] = item
        except ValueError as exc:
            rejected.append(f"第 {i} 条略过，{exc}")
    # 与候选表顺序一致。每行业最多一条行业逻辑和一条公司逻辑。
    chosen = [accepted[s, company] for s in scope for company in (False, True) if (s, company) in accepted]
    return chosen, rejected


def render(doc, rows, items):
    if not items:
        return
    scope = targets(rows)
    doc.parts.append('<section class="theses"><h2>看涨逻辑</h2>')
    for item in items:
        board = scope[item["行业代码"]]
        subject = board["行业"]
        code = item.get("股票代码")
        if code:
            subject += f' · {board["标的"][code]} {code}'
        doc.parts.append(f'<article><h3>{escape(subject)} <small>{escape(item["方向"])}</small></h3>')
        for source in item["依据"]:
            doc.parts.append(f'<p>{escape(source["事实"])} <a href="{escape(source["链接"])}">'
                             f'{escape(source["标题"])} · {escape(source["公开时间"])}</a></p>')
        for label, key in (("可能影响", "传导"), ("后续验证", "跟踪"), ("失效条件", "失效")):
            doc.parts.append(f'<p><b>{label}</b>　{escape(item[key])}</p>')
        doc.parts.append('</article>')
    doc.parts.append('</section>')
