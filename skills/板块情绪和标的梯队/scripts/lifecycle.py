"""申万三级的日线阶段诊断。每个观察日独立截断输入，禁止用当日赢家解释此前的扩散。"""
from html import escape
from math import prod
from statistics import fmean, median

from src.reports.html_report import fmt


def change(returns):
    return (prod(1 + x / 100 for x in returns) - 1) * 100


def snapshot(history, market, names, day):
    """25 日窗口，前 20 日确定参照股，后 5 日检验参与面。成员仍是网站的固定名单。"""
    if len(history) < 25 or min(map(len, history[-25:])) < 10:
        return None
    rows = history[-25:]
    # 行业收益沿用逐日可交易成分。停牌会中断个股窗口，不能把停牌当 0 收益。
    returns = [fmean(float(b.change_pct) for b in group.values()) for group in rows]
    before, recent = rows[:-5], rows[-5:]
    eligible = set.intersection(*(set(g) for g in before))
    eligible = sorted(c for c in eligible if before[-1][c].st is False)
    if len(eligible) < 10:
        return None
    prior = {c: change(float(g[c].change_pct) for g in before) for c in eligible}
    head = max(prior, key=prior.get)
    # 即使领涨股在后续停牌，也不换成下一名。
    leader_ok = all(head in g for g in recent)
    front = change(float(g[head].change_pct) for g in recent) if leader_ok else None
    others = change(fmean(float(b.change_pct) for c,b in g.items() if c != head) for g in recent)
    part = [100*sum(b.change_pct > 0 for c,b in g.items() if c != head) /
            (len(g) - int(head in g)) for g in recent]
    above = []
    for c in sorted(set.intersection(*(set(g) for g in rows[-20:]))):
        level, closes = 1., []
        for g in rows[-20:]:
            level *= 1 + float(g[c].change_pct)/100
            closes.append(level)
        above.append(level > fmean(closes))
    if len(above) < 10:
        return None
    concentration = []
    for g in rows[-10:]:
        amounts = sorted((float(b.amount_cny or 0) for b in g.values()), reverse=True)
        if sum(amounts) <= 0:
            return None
        concentration.append(100*sum(amounts[:3])/sum(amounts))
    five, twenty = change(returns[-5:]), change(returns[-20:])
    return dict(日期=str(day), 五日=five, 二十日=twenty, 五日超额=five-change(market[-5:]),
                二十日超额=twenty-change(market[-20:]), 前段超额=change(returns[:20])-change(market[-25:-5]),
                站上均线=100*fmean(above), 均线样本=len(above), 同伴五日=others,
                同伴上涨面=fmean(part), 近三日过半=sum(x>50 for x in part[-3:]),
                前期股=head, 简称=names.get(head) or head[-6:], 前期涨幅=prior[head],
                前期股五日=front, 前三集中度=fmean(concentration[-5:]),
                集中变化=fmean(concentration[-5:])-fmean(concentration[:5]),
                末日中位=median(float(b.change_pct) for b in recent[-1].values()))


# 用可证伪的条件描述状态，不把阶段假设成必经的固定顺序。
GUIDE = {
    "退潮": "前段有超额，近期领涨股和同伴一起回落，均线参与面收缩。若同伴重回正收益且广度修复，再复核退潮判断。",
    "局部集中": "前期强股延续，其他成分整体未跟上，成交更集中。若同伴转正并连续过半上涨，重新检查扩散。",
    "强弱分化": "前期强股与同伴表现背离，成交集中证据有限。观察行业中位数能否跟上。",
    "修复观察": "前期参与面偏弱，近期同伴回升。若均线参与面站稳六成、20 日超额转正，再确认趋势。",
    "扩散": "多数成分站上均线，剔除前期强股仍上涨。若同伴转负或上涨家数持续不过半，扩散依据减弱。",
    "启动观察": "近期开始跑赢，更多成分收复均线。还要看中期超额与参与面能否延续。",
    "趋势降温": "中期仍有超额，但站上均线的比例已经下降。若同伴也转弱，复核退潮风险。若多数重新站上均线且参与回升，再查扩散。",
    "趋势延续": "中期超额与参与面仍有支持。若同伴五日转负且均线参与面回落，复核是否进入分化。",
    "相对防御": "行业五日下跌但跌幅小于市场。先看剔除前期强股后的收益能否转正。",
    "持续偏弱": "行业五日和二十日均下跌，站上均线者较少。留意中位数和均线参与面能否同步修复。",
    "整理分歧": "价格、超额和参与面尚未形成一致方向。观察同伴收益和均线参与面是否同向变化。",
    "样本不足": "连续样本不足，暂不定阶段。检查有效成分数、停牌和行情缺口。",
}


def classify(x, old):
    if not x or not old:
        return "样本不足"
    breadth = x["站上均线"]
    delta = breadth - old["站上均线"]
    other, lead = x["同伴五日"], x["前期股五日"]
    spread = other > 0 and x["近三日过半"] >= 2
    if (x["前段超额"] > 0 and x["五日超额"] < 0 and x["五日"] < 0
            and other < 0 and lead is not None and lead < 0 and delta <= -10):
        return "退潮"
    if (x["前期涨幅"] > 0 and lead is not None and lead > 0 and other <= 0
            and x["同伴上涨面"] < 50):
        return "局部集中" if x["集中变化"] >= 3 else "强弱分化"
    if x["五日"] > 0 and x["五日超额"] > 0 and spread:
        if old["站上均线"] < 40 and delta >= 10:
            return "修复观察"
        if breadth >= 60 and x["二十日超额"] > 0:
            return "扩散"
        if delta >= 10 and old["五日超额"] <= 0:
            return "启动观察"
    if x["五日"] < 0 and x["五日超额"] > 0:
        return "相对防御"
    if x["二十日超额"] > 0 and x["二十日"] > 0 and delta <= -10:
        return "趋势降温"
    if x["二十日超额"] > 0 and x["二十日"] > 0 and breadth >= 55 and other > 0:
        return "趋势延续"
    if x["二十日"] < 0 and x["五日"] < 0 and breadth < 40:
        return "持续偏弱"
    return "整理分歧"


def assess(history, market, names, days):
    """比较相隔 5 日的两个完整窗口，保留最近十个评价日和当日证据。"""
    points = {}
    trail = []
    for end in range(max(25, len(days)-14), len(days)+1):
        x = points[end] = snapshot(history[:end], market[:end], names, days[end-1])
        if end < max(30, len(days)-9):
            continue
        old = points.get(end-5)
        stage = classify(x, old)
        trail.append(dict(日期=str(days[end-1]), 阶段=stage))
    if not trail:
        return dict(阶段="样本不足", 轨迹=[], 观察=GUIDE["样本不足"])
    stage = trail[-1]["阶段"]
    out = dict(阶段=stage, 轨迹=trail, 观察=GUIDE[stage])
    if stage != "样本不足":
        out.update(points[len(days)])
        out["五日前均线"] = points[len(days)-5]["站上均线"]
        out["冻结日"] = str(days[-6])
    return out


def render(doc, rows):
    items = [r for r in rows if "生命周期" in r]
    if not items:
        return
    body = []
    for row in items:
        x = row["生命周期"]
        path = []
        for t in x["轨迹"]:
            if path and path[-1][0] == t["阶段"]:
                path[-1][2] = t["日期"]
            else:
                path.append([t["阶段"], t["日期"], t["日期"]])
        flow = " → ".join(a[5:] + (" 至 "+b[5:] if b != a else "")+" "+s for s,a,b in path)
        label = escape(row["名称"])
        detail = ""
        if "冻结日" in x:
            head = escape(x["简称"])+" "+x["前期股"][-6:]
            title = "前期强股" if x["前期涨幅"]>0 else "前期相对领先股"
            lead = fmt(x["前期股五日"],"%") if x["前期股五日"] is not None else "样本中断"
            detail = (f'<div class="cycle-facts"><div>5 / 20 日超额（百分点）<b>{x["五日超额"]:+.2f} / {x["二十日超额"]:+.2f}</b>'
                      f'行业同期 {x["五日"]:+.2f}% / {x["二十日"]:+.2f}%</div>'
                      f'<div>站上 MA20 · 五日前至今<b>{x["五日前均线"]:.1f}% → {x["站上均线"]:.1f}%</b>'
                      f'当前有效 {x["均线样本"]} 家</div><div>前三成交额占比 · 近 5 日均值'
                      f'<b>{x["前三集中度"]:.1f}%</b>较前 5 日 {x["集中变化"]:+.1f} 个百分点</div></div>'
                      f'<p>{x["冻结日"]} 锁定{title} {head}，当时近 20 日涨跌 {x["前期涨幅"]:+.2f}%。'
                      f'随后 5 日该股 {lead}，其余成分等权 {x["同伴五日"]:+.2f}%，'
                      f'近 3 日中有 {x["近三日过半"]} 日其余成分上涨家数过半。</p>')
        body.append(f'<article><h3>{label}　<span>{x["阶段"]}</span></h3>'
                    f'<p>{x["观察"]}</p>{detail}<p class="history">{flow}</p></article>')
    doc.parts.append('<section class="cycles"><h2>板块生命周期</h2>'
                     '<p>从左到右为最近至多 10 个交易日的观察。阶段可以跳转，短暂切换需继续验证。'
                     '各日用五日前的 20 日涨幅第一名作参照，与今日梯队候选可能不同。</p>'
                     + "".join(body) +
                     '<p>用固定名单逐日截断行情，历史可能存在成分偏差。超额以沪深等权为基准。'
                     '每日至少 10 家，需 30 日窗口。阶段阈值用于描述交易结构，不预测收益或企业景气。</p></section>')
