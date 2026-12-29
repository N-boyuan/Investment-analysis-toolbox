"""离线 HTML，所有图形随页面内联，不依赖外部字体、图表服务或 JavaScript。"""
from html import escape as e
from src.data.storage import WORKSPACE
from . import SKILL_DIR
from .analysis import market_summary, mood
from .layers import environment, structure
from .sources import FUNDS

NAMES = {"sh.000001":"上证综指", "sh.000300":"沪深 300", "sh.000905":"中证 500",
         "sh.000852":"中证 1000", "sz.399001":"深证成指", "sz.399006":"创业板指"}


def num(x, suffix="", digits=2):
    return "—" if x is None else f"{x:,.{digits}f}{suffix}"


def signed(x, suffix="%"):
    if x is None:
        return "—"
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f'<span class="{cls}">{x:+,.2f}{suffix}</span>'


def cash(x):
    return "—" if x is None else signed(x/1e8, "")


def table(headings, rows, cls=""):
    head = "".join(f"<th>{t}</th>" for t in headings)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def row(*cells):
    return "<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"


def spark(values):
    if len(values) < 2:
        return "—"
    floor, ceil = min(values), max(values)
    coords = " ".join(f"{2+i*116/(len(values)-1):.2f},{32-28*(x-floor)/(ceil-floor or 1):.2f}"
                      for i,x in enumerate(values))
    color = "#ae4733" if values[-1] >= values[0] else "#087866"
    return f'<svg viewBox="0 0 120 36" class="spark" aria-label="收盘价路径"><polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2"/></svg>'


def market_view(d):
    boxes = ""
    m = d["market"]
    for k, value, info in [
        ("上涨占比", num(m["up_pct"],"%"), f'{m["up"]:,} 涨 · {m["down"]:,} 跌 · {m["flat"]:,} 平'),
        ("上涨组成交额占比", num(m["up_amount_all_pct"],"%"), "额价差 " + num(m["amount_gap_all_pp"], " 个百分点")),
        ("金额版 TRIN", num(m["trin_amount"]), "股数版 " + num(m["trin"])),
        ("成交额量比", num(m["turnover"]["ratio_5d"]," 倍"), "总额 " + num(m["amount"]/1e8 if m["amount"] else None," 亿元"))]:
        boxes += f'<div><small>{k}</small><strong>{value}</strong><span>{info}</span></div>'
    return '<div class="stats">'+boxes+'</div>'


def indices(d):
    rows = []
    for code, name in NAMES.items():
        line = d["indices"].get(code, {})
        prices = d["prices"].get(code, {})
        members = d["index_breadth"].get(code)
        cover = (num(members["up_pct"],"%") + f'<small>有效 {members["n"]}/{members["members"]}</small>') if members else "—"
        rows.append(row(name, num(prices.get(d["date"])), spark(list(prices.values())),
                        signed(line.get("change_pct")), signed(line.get("return20_pct")),
                        signed(line.get("return60_pct")), cover))
    return table(["指数","收盘点位","近 60 日走势","当日","20 日","60 日","成分上涨占比"], "".join(rows))


def distribution(d):
    rows = []
    for day, m in d["series"].items():
        if not m:
            rows.append(row(day[5:], "缺数据", "—", "—", "—", "—", "—"))
            continue
        def pair(field):
            val = m[field]
            if val is None:
                return "—"
            return f'<div class="track"><i style="width:{val:.2f}%"></i></div>{val:.1f}%'
        rows.append(row(day[5:], f'{m["n"]:,}', pair("up_pct"), pair("up_amount_all_pct"),
                        signed(m["amount_gap_all_pp"],""), num(m["trin_amount"]),
                        num(m["amount"]/1e8 if m["amount"] else None, "", 0)))
    return table(["日期","有效家数","上涨家数占比","上涨金额占比","差值 / 百分点","金额 TRIN","成交 / 亿元"],"".join(rows),"dist")


def sectors(d):
    items = sorted(((name, r) for name,r in d["sectors"].items() if r["n"] >= 5 and r["amount"] is not None
                    and name != "未分类"), key=lambda t: -t[1]["amount"])[:6]
    rows = [row(e(name),r["n"],num(r["amount"]/1e8),num(r["up_pct"],"%"),signed(r["median_pct"]))
            for name,r in items]
    extra = ""
    if len(d["leaders"]) == 2:
        left, right = d["leaders"]
        rest = d["rest"]
        extra = (f'下跌组成交额中，{e(left[0])}占 {left[1]:.2f}%，{e(right[0])}占 {right[1]:.2f}%，'
                 f'两者合计 <b>{left[1]+right[1]:.2f}%</b>。事后剔除这两个行业的全部股票，'
                 f'剩余 {rest["n"]:,} 只的额价差为 <b>{num(rest["amount_gap_all_pp"]," 个百分点")}</b>。'
                 '这项比较衡量成交集中度，无法据此确定指数点位贡献。')
        if (rest["amount_gap_all_pp"] or 0) < 0 and (d["market"]["amount_gap_all_pp"] or 0) < 0:
            extra += "剔除后缺口仍为负，其他行业合计也存在同方向的分歧。"
    return '<p>'+extra+'</p>'+table(["行业 · 按成交额取前六","样本","成交 / 亿元","上涨占比","涨跌中位数"],"".join(rows))


def pcr_cause(p, c, a, b):
    # 用交叉乘积判断方向，避免显示值四舍五入影响判断。
    diff = p*b-a*c
    if not diff:
        return "比值持平"
    direction = "比值升" if diff > 0 else "比值降"
    if p == a:
        return direction + "，仅认购变化"
    if c == b:
        return direction + "，仅认沽变化"
    if (p-a)*(c-b) < 0:
        return direction + ("，沽增购减" if p > a else "，沽减购增")
    side = "认沽" if (diff > 0) == (p > a) else "认购"
    return direction + "，" + side + ("增幅更大" if p > a else "降幅更大")


def derivatives(v, sources):
    prev = sources.get("pcr_prev", {}).get("day","—")
    rows, changes = [], []
    for code, vals in (v.get("pcr") or {}).items():
        p,c,op,oc = vals
        old = (v.get("pcr_prev") or {}).get(code)
        a,b = p/c, op/oc
        name = FUNDS[code]+" ETF"
        rows.append(row(name+" · "+code, f"{p:,} / {c:,}", num(a,"",3),
                        signed(a-old[0]/old[1],"") if old else "—",f"{op:,} / {oc:,}",num(b,"",3),
                        signed(b-old[2]/old[3],"") if old else "—"))
        if old:
            delta = [signed(100*(x-y)/y) if y else ("从零增加" if x else "均为零")
                     for x,y in zip(vals,old)]
            changes.append(row(name, *delta[:2], pcr_cause(p,c,*old[:2]),
                               *delta[2:], pcr_cause(op,oc,*old[2:])))
    if not rows:
        return '<p>未取得同日上交所分标的期权记录，不判断保护需求。</p>'
    detail = (table(["与基准日相比","认沽成交","认购成交","成交 PCR","认沽持仓","认购持仓","持仓 PCR"],"".join(changes))
              if changes else "<p>缺少同标的基准数据，暂不比较。</p>")
    return (f"<p>PCR＝认沽张数÷认购张数。成交看当天交易，持仓看收盘未平仓合约。与 {prev} 比较，汇总各到期月和行权价，变化列为比值之差。</p>" +
            table(["上交所标的","成交 · 沽 / 购","成交比","变化","持仓 · 沽 / 购","持仓比","变化"],"".join(rows)) +
            detail + '<p class="sub">比值上升也可能源于认购减少。若怀疑保护需求增加，先看认沽持仓是否增加，再核对换月、买卖方向与开平仓。仅凭张数无法判断多空。</p>')


def flow_blocks(net):
    def main(k):
        return (net.get(k) or {}).get("main")
    a,b,c = map(main, ("1","5","20"))
    if a is None or b is None:
        return ""
    recent = (b-a)/4
    text = ""
    if c is not None:
        text = f"较早 15 日日均 {(c-b)/15e8:+,.2f}，"
    text += f"此前 4 日日均 {recent/1e8:+,.2f}，当日 {a/1e8:+,.2f}（亿元）。"
    if a*recent < 0:
        text += "当日转为净流入。" if a > 0 else "当日转为净流出。"
    elif a*recent > 0 and a != recent:
        text += "当日净流" + ("入" if a > 0 else "出") + "较此前四日日均" + ("扩大。" if abs(a)>abs(recent) else "收窄。")
    return "主力分单按不重叠时段比较，" + text


def flows(d):
    f = d["flow"]
    if not f:
        return "<p>" + e(d["warning"]) + "</p>"
    rows = []
    for n in ("1","5","20"):
        window = f["net_by_sessions"].get(n) or {}
        rows.append(row(n+" 日", *(cash(window.get(k)) for k in ("main","super_large","large","medium","small"))))
    desc = flow_blocks(f["net_by_sessions"])
    return (f'<p>{desc}{e(d["warning"])}</p>' + table(["累计窗口","主力","超大单","大单","中单","小单"],"".join(rows)) +
            '<p class="sub">单位为亿元。东方财富按订单规模分类，主力已含大单和超大单。三个时间窗重叠，不相加。分单数据不能用来识别机构账户，也不等同于 ETF 申赎。</p>')


def provenance(d):
    rows = ""
    if d["flow"]:
        flow = d["flow"]
        rows += row(f'<a href="{e(flow["source"])}">东方财富 · 沪深分单</a>', e(flow["date"]),
                    e(flow["fetched_at"][:19].replace("T"," ")), "实际交易日")
    for r in d["sources"].values():
        stamp = r.get("fetched_at","—").replace("T"," ")[:19]
        rows += row(f'<a href="{e(r["url"])}">{e(r["label"])}</a>', r["day"], stamp, e(r.get("issue","已核对日期")))
    for day, label, url in d["notes"].get("notes",[]):
        rows += row(f'<a href="{e(url)}">{e(label)}</a>',e(day),e(d["notes"]["checked"]),"人工核对")
    return table(["来源链接","数据或发布日","北京时间 · 采集或核对","状态"],rows)


def synthesis(d, v):
    """用价格趋势、资金与同标的 PCR 提供反证，避免只凭一个 TRIN 值下结论。"""
    signals = []
    csi = d["indices"]["sh.000300"]
    if csi.get("return60_pct") is not None:
        weak = sum((x.get("return60_pct") or 0) < 0 for x in d["indices"].values())
        signals.append(f'沪深 300 近 60 日收益 {csi["return60_pct"]:+.2f}%，六个指数中有 {weak} 个下跌。')
    if d["flow"]:
        windows = d["flow"]["net_by_sessions"]
        if all((windows.get(k) or {}).get("main") is not None and windows[k]["main"] < 0 for k in ("1","5","20")):
            signals.append('主力分单在 1、5、20 日窗口均为负，资金分布尚未确认普遍回暖。')
    curr, prev = (v.get(k) or {} for k in ("pcr", "pcr_prev"))
    if "510300" in curr and "510300" in prev:
        p,c,op,oc = curr["510300"]
        a,b,x,y = prev["510300"]
        if p/c < a/b and op/oc < x/y:
            signals.append('不过沪深 300 ETF 两项认沽认购比均低于五个交易日前，期权端没有显示同步升温的避险迹象。')
    return "".join(signals)


def render(d):
    day, m, audit = d["date"], d["market"], d["coverage"]
    v = {k:r["value"] for k,r in d["sources"].items()}
    summary, env = environment(d,v)
    title, conclusion, watch = market_summary(d)
    n,status = d["verdict"]
    css = (SKILL_DIR / "assets" / "style.css").read_text(encoding="utf8")
    references = (SKILL_DIR / "references").relative_to(WORKSPACE.parent).as_posix()
    base = "../../../market/reports/" + day + "/"
    ratio = m["turnover"]["ratio_5d"]
    power = ("当日成交额比此前五个交易日日均值" + ("增加 " if ratio >= 1 else "减少 ") +
             f"{abs(ratio-1)*100:.2f}%。") if ratio is not None else "成交额窗口不完整。"
    current = d["index_breadth"]["sh.000300"]["up_pct"]
    index_gap = "沪深 300 成分覆盖不足。"
    if current is not None:
        diff = current - m["up_pct"]
        comparison = f'比全市场{"低" if diff < 0 else "高"} {abs(diff):.2f} 个百分点' if diff else "与全市场相同"
        index_gap = f'沪深 300 成分股上涨占比为 {current:.2f}%，{comparison}。'
    amount = (f'平均每只下跌股票的成交金额是上涨股票的 <b>{m["trin_amount"]:.2f} 倍</b>。'
              if m["trin_amount"] is not None else "涨跌组不全或金额不足，TRIN 不可用。")
    history = [x for x in d["series"].values() if x and x["up_pct"] is not None]
    count = sum(mood(x) != "分化" for x in history)
    swings = f"最近 {len(history)} 个有数据的交易日里，有 {count} 日达到普涨或普跌标准。"
    if len(history) >= 2:
        swings += f'上一交易样本的上涨占比为 {history[-2]["up_pct"]:.2f}%，本日为 {m["up_pct"]:.2f}%。'
    flow_link = f'<a href="{base}fund_flow.json">分单净额</a>' if d["flow"] else ""
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{day} · 布鲁斯的金融宝藏｜大盘环境</title>
<style>{css}</style></head><body>
<header><div><b>布鲁斯的金融宝藏</b><span>沪深 A 股 / 盘后研究</span>
<nav><a href="#summary">结论</a><a href="#macro">环境</a><a href="#structure">结构</a><a href="#market">波动</a><a href="#money">资金</a><a href="#sources">来源</a></nav></div></header>
<main><section class="hero" id="summary"><div class="eyebrow"><strong>01　市场结论</strong><span>交易日 {day}　·　{mood(m)}</span><span>有效 {audit['included']:,} / 在交易 {audit['active']:,}</span></div>
<h1>{e(title)}</h1><p class="conclusion">{e(conclusion)}</p>
<p class="watch"><b>下一交易日</b>{e(watch)}</p>
{market_view(d)}</section>
<section id="macro"><h2><em>02</em>市场环境<small>月度 / 季度</small></h2>
<p class="lead">{summary}</p>{env}<p class="sub">1 个基点（BP）等于 0.01 个百分点。环境用于理解融资与估值背景，无法单独给出启动日期。</p></section>
<section id="structure"><h2><em>03</em>中期结构<small>两至三个月</small></h2>
<p class="lead">{status}　·　已有明确位置判据 {n} / 6</p>
<p>下表的待定表示尚不能从读数推导出 A 股位置。六项中至少四项有可复核的位置判据才综合判断，至少四项同向才记一致。中性不算方向，待定不算中性。</p>
{table(["观察项与数据日","读数、口径与局限","位置"], structure(d,v),"struct")}
<p class="sub">日频数据按各行日期，季度持仓使用已披露样本。读数在本次生成时可见，准确发布时间未核实的网页仅用于事后复盘。新季报、合约换月或 ETF 拆分时重新核对。</p></section>
<section id="market"><h2><em>04</em>短期波动<small>数天至两周</small></h2>
<p class="lead">{synthesis(d,v)}</p>
<h3>宽基指数与参与面</h3><p>{index_gap}</p>{indices(d)}
<p class="sub">曲线以各自区间高低点缩放，仅看走势。20 日、60 日为区间收益。成分广度只覆盖沪深 300 与中证 500。</p>
<h3>成交跟上了上涨家数吗？</h3><p>{swings}{amount}{power}</p>{distribution(d)}
<p class="sub">上涨比例 ≥80% 为普涨，≤20% 为普跌。两种占比均含平盘，差值为金额占比减家数占比。TRIN 只用涨跌两组。这三项共用同一分组，只计一组证据。此前各日用当天有效日线，本日另核交易名单。</p>
<h3>下跌组的成交集中在哪里？</h3>{sectors(d)}
<h3>期权成交与持仓 PCR</h3>{derivatives(v,d["sources"])}</section>
<section id="money"><h2><em>05</em>资金流向<small>东方财富分单</small></h2>{flows(d)}</section>
<section class="next"><h2>下一次复核</h2>
<p>若沪深 300 回升，检查成分股与全市场上涨占比能否分别超过 50%、量比能否高于 1。三项同时出现，才把反弹视为有较广参与的候选。</p>
<p>若指数走强但成分股上涨不足一半，尤其当额价差扩大时，优先检查成交是否集中于少数股票。若广度跌至 20% 以下，短期应重新按普跌评估。</p>
<small>以上是项目的复核条件，不是作者公开的买卖指令。缺项不推断，未验证预测收益。</small></section>
<section id="sources"><h2>依据与复算<small>本地快照与公开资料</small></h2>
<p>请求截至 {d["requested"]}，实际交易日 {day}。名单 {audit["listed"]:,} 只，排除无有效交易状态 {audit["listed"]-audit["active"]} 只，另剔除 {len(audit["excluded"])} 只。生成于 {d["generated"]}。</p>
<div class="refs"><a href="{base}日报.md">BaoStock 日报</a><a href="{base}stocks.csv">股票明细</a><a href="{base}metrics.json">指标 JSON</a>{flow_link}
<a href="../../../../{e(references)}/材料与归因.md">三集方法与时间索引</a></div>
<details><summary>展开逐项数据来源、日期和缺口</summary>{provenance(d)}</details></section>
<footer>布鲁斯的金融宝藏　 /　 市场观察　 ·　 {day}　 /　 研究记录，不构成投资建议</footer></main></body></html>"""
