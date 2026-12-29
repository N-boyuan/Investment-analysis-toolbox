"""只根据指定日期的实际观测作判断。辅助代理和未校准的指标不取得方向票。"""
from datetime import date

from src.features.breadth import report_breadth
from src.reports.market_report import MarketReport

SIX = ("估值位置", "股债利差", "稳定资金持仓", "IF 年化基差", "宽基 ETF 份额", "恒生指数")


def verdict(votes):
    """中性算覆盖，不算多空；不能把观测数量视为确认数量。"""
    if len(votes) != 6 or not set(votes) <= {"偏高", "偏低", "中性", "待定"}:
        raise ValueError("六项必须逐项记录")
    n = 6 - votes.count("待定")
    if n < 4:
        return n, "仅观察，暂不定位"
    for direction in ("偏高", "偏低"):
        if votes.count(direction) >= 4:
            return n, "方向一致 · " + direction
    return n, "各项分歧"


def basis(spot, future, remaining):
    """按视频的现货减期货口径。距到期不足一天时不计算。"""
    if remaining <= 0 or spot <= 0 or future <= 0:
        return None
    return (spot - future) / spot * 365 / remaining * 100


def group_detail(rows, market):
    """用市场接口返回的逐股明细核对成交集中度，剔除贡献最大的两个行业再复算。"""
    current = report_breadth(rows)
    for k in ("up", "flat", "down", "amount", "up_amount", "down_amount"):
        if market[k] != current[k]:
            raise ValueError("明细和市场日报不匹配，请重建 " + k)
    totals = {}
    if not market["down_amount"]:
        return [], None
    for r in rows:
        if r["change_pct"] < 0 and r["industry"] != "未分类":
            sector = r["industry"]
            totals[sector] = totals.get(sector, 0) + r["amount"]
    leaders = sorted(totals, key=totals.get, reverse=True)[:2]
    other = report_breadth([r for r in rows if r["industry"] not in leaders])
    return [(k, totals[k] / market["down_amount"] * 100) for k in leaders], other


def positions(notes, day):
    """只有带可见日期、依据和规则的人工校准记录才能定方向，禁止默认填中性。"""
    result = {}
    for name, item in notes.get("positions", {}).items():
        if name not in SIX or not item.get("rule") or not item.get("source", "").startswith("https://"):
            raise ValueError("缺少结构项判据或出处")
        observed, known, expires = (date.fromisoformat(item[k]) for k in ("observed","available","valid_to"))
        if observed <= known <= date.fromisoformat(day) <= expires:
            result[name] = item
    return result


def compute(report: MarketReport, notes, flow):
    """仅扩展报告副本，保持公共接口返回的指标结构不变。"""
    day = report.day.isoformat()
    data = report.metrics.copy()
    if data["date"] != day or data["market"]["n"] != data["coverage"]["included"]:
        raise ValueError("市场日报不是指定交易日或覆盖数不一致")
    if notes and notes["day"] != day:
        raise ValueError("补充证据与分析日不匹配")
    if flow and (flow["date"] != day or flow["unit"] != "CNY"):
        raise ValueError("资金流向的日期或单位错误")
    index = {code: dict(sorted(prices.items())[-61:]) for code, prices in report.closes.items()}
    sessions = list(index["sh.000300"])
    if not sessions or sessions[-1] != day:
        raise ValueError("缺少当日沪深 300 收盘价")
    series = {d: report.breadth_by_day.get(d) for d in sessions[-6:]}
    leaders, rest = group_detail(report.stocks, data["market"])
    positions_today = positions(notes, day)
    votes = [positions_today.get(name, {}).get("direction", "待定") for name in SIX]
    data.update(prices=index, series=series, leaders=leaders, rest=rest, notes=notes,
                positions=positions_today, verdict=verdict(votes), flow=flow)
    return data, sessions


def mood(m):
    q = m["up_pct"]
    return "普涨" if q >= 80 else "普跌" if q <= 20 else "分化"


def _headline(market, previous, change):
    """先判断普涨、普跌及其转换，再描述指数与多数个股的分歧。"""
    state = mood(market)
    if state == "普涨":
        return "个股普涨，但沪深 300 收跌" if change is not None and change < 0 else "多数个股走强，市场呈现普涨格局"
    if state == "普跌":
        return "沪深 300 收涨，但个股普跌" if change is not None and change > 0 else "上涨股票不超过两成，市场普跌"
    if previous and mood(previous) == "普涨":
        return "普涨未能延续，市场重回分化"
    if previous and mood(previous) == "普跌":
        return "普跌有所缓解，个股表现仍有分化"
    if change is not None:
        if change < 0 and market["up_pct"] > 50:
            return "多数个股上涨，沪深 300 逆势收跌"
        if change > 0 and market["up_pct"] < 50:
            return "沪深 300 收涨，涨势尚未扩散至多数个股"
        if change > 0 and market["up_pct"] > 50:
            return "指数与多数个股同步走强，市场仍有分化"
        if change < 0 and market["down"] > market["n"] / 2:
            return "沪深 300 与多数个股同步走弱"
    return "个股表现分化，关注上涨范围和成交分布"


def market_summary(data):
    """生成首章。成交额描述交易分布，净流向只取当日分单，两者不互相推算。"""
    m = data["market"]
    up = m["up_pct"]
    csi = data["indices"]["sh.000300"].get("change_pct")
    members = data["index_breadth"]["sh.000300"].get("up_pct")
    # 序列已按交易日排序，缺少上一日时不能越过空档与更早的快照比较。
    series = list(data["series"].values())
    prev = series[-2] if len(series) >= 2 else None
    title = _headline(m, prev, csi)
    if prev and round(prev["up_pct"], 2) != round(up, 2):
        move = "升至" if up > prev["up_pct"] else "降至"
        breadth = f'上涨股票占比从上一交易日的 {prev["up_pct"]:.2f}% {move} {up:.2f}%。'
    else:
        breadth = f'沪深两市有 {up:.2f}% 的股票上涨。'

    changes = [x.get("change_pct") for x in data["indices"].values()]
    all_down = len(changes) == 6 and all(x is not None and x < 0 for x in changes)
    all_up = len(changes) == 6 and all(x is not None and x > 0 for x in changes)
    if all_down:
        price = "六个主要指数全部收跌"
    elif all_up:
        price = "六个主要指数全部收涨"
    elif csi is None:
        price = "沪深 300 当日涨跌幅缺失"
    else:
        price = f'沪深 300 {"上涨" if csi > 0 else "下跌"} {abs(csi):.2f}%' if csi else "沪深 300 收平"
    if members is not None:
        subject = "沪深 300 成分股" if all_down or all_up else "其成分股"
        price += f'，{subject}中{"仅" if members < 50 else "有"} {members:.2f}% 上涨'
    price += "。"

    share, gap = m["up_amount_all_pct"], m["amount_gap_all_pp"]
    ratio = m["turnover"]["ratio_5d"]
    if gap is None or share is None:
        activity = "成交额数据不足，暂时无法判断交易集中在哪一侧。"
    elif up > 50 and share < 50:
        volume = "两市成交额高于前五日均值，但" if ratio is not None and ratio > 1 else ""
        activity = f"{volume}上涨股票仅占总成交额的 {share:.2f}%。"
    elif up < 50 and share > 50:
        activity = f"不到一半的股票上涨，却贡献了 {share:.2f}% 的成交额，交易活跃度集中在上涨一侧。"
    elif gap > 0:
        activity = "上涨股的成交额占比高于家数占比，交易活跃度偏向上涨一侧。"
    elif gap < 0:
        activity = "上涨股的成交额占比低于家数占比，按成交金额看，涨势弱于家数所显示的水平。"
    else:
        activity = "上涨股的成交额占比与家数占比相同。"

    net = (data.get("flow") or {}).get("net_by_sessions", {}).get("1") or {}
    main = net.get("main")
    if main is None:
        flow = "当日分单数据缺失，无法核实大额订单的净流向。"
    elif main == 0:
        flow = "按东方财富分单口径，大单和超大单的净额合计为零。"
    else:
        direction = "净流入" if main > 0 else "净流出"
        flow = f"据东方财富统计，大单和超大单合计{direction} {abs(main)/1e8:,.2f} 亿元。"
        if main < 0 and up > 50 and gap is not None and gap < 0:
            flow += "个股虽涨多跌少，但成交和资金流向尚未确认市场全面转强。"
        elif main > 0 and up < 50:
            flow += "大额订单净流入与多数股票的表现并不同步。"

    n, status = data["verdict"]
    if n < 4:
        horizon = "现有证据不足以判断中期顶底。"
    elif status.startswith("方向一致"):
        horizon = f"至少四项指标指向中期位置{status[-2:]}，具体转折时间仍不确定。"
    else:
        horizon = "中期指标尚未形成一致判断。"

    if members is None or gap is None or ratio is None or csi is None:
        watch = "先补齐指数、成分股与成交数据，再判断股价和成交是否同步走强。"
    elif csi > 0 and members > 50 and gap > 0 and ratio > 1:
        watch = "若指数继续走高，观察能否维持过半成分股上涨，且上涨股成交占比继续高于家数占比。"
    elif up <= 20:
        watch = "先看上涨股票占比能否回到两成以上，再看沪深 300 能否与多数成分股同步回升。"
    elif members <= 50:
        watch = "观察沪深 300 能否与过半成分股同步上涨。若只有指数走强，反弹的覆盖面仍然有限。"
    elif gap <= 0:
        watch = "关注上涨股的成交额占比能否超过家数占比，判断交易活跃度能否跟上股价表现。"
    else:
        watch = "观察沪深 300 能否在两市成交额高于前五日均值的同时走强。"
    return title, breadth + price + activity + flow + horizon, watch
