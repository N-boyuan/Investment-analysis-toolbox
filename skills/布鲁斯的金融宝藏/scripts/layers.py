"""环境层和结构层。网页补录按交易日绑定，所有单位在计算处明确转换。"""
from datetime import date
from html import escape
from statistics import mean

from .analysis import SIX, basis
from .sources import FUNDS


def change(now, then):
    return (now / then - 1) * 100


def environment(data, values):
    notes = data["notes"]
    pe, bonds = values["hspe"], values["bond"]
    summaries = []
    blocks = []

    def block(title, value, detail):
        blocks.append(f'<article><h3>{title}</h3><strong>{value}</strong><p>{detail}</p></article>')

    if pe:
        level = "高于" if pe["pct"] > 50 else "低于" if pe["pct"] < 50 else "等于"
        summaries.append(f"沪深 300 的 PE {level}自身近十年中位数")
        block("沪深 300 估值", f'{pe["pe"]:.2f} 倍 · 第 {pe["pct"]:.1f} 百分位',
              f'百分位网站的近 10 年序列中，约 {pe["pct"]:.1f}% 的记录低于当前读数。'
              '这是该站指数 PE 口径，不与成分股 PE 中位数或其他供应商的分位拼接。')
    else:
        block("沪深 300 估值", "待核", "缺少同日指数 PE 及其近十年分位。")
    if bonds:
        day, cn, us = bonds[-1]
        detail = ""
        if len(bonds) >= 61:
            diff = 100 * (cn - bonds[-61][1])
            detail = f'较 {bonds[-61][0]}（60 个观测日前）变化 {diff:+.2f} BP。'
            summaries.append("国内长端利率" + ("回落，折现压力减轻" if diff < 0 else "上行，需留意估值压力" if diff > 0 else "持平"))
        if us is not None:
            detail += f'美国同期 {us:.2f}%，中减美为 {cn-us:+.2f} 个百分点。两地收市有时差。'
        block("十年期国债收益率", f'中国 {cn:.4f}%', detail + '来源为东方财富日频曲线。')
    else:
        block("十年期国债收益率", "待核", "缺少同日国债曲线，不计算跨市场利差。")
    m = notes.get("money")
    if m:
        a = m["rate"]
        drift = 100*(mean(m["dr001"]) - a)
        seven = 100*(mean(m["dr007"]) - a)
        summaries.append("隔夜资金价格贴近政策利率" if abs(drift) < 1 else f"隔夜资金均值与政策利率相差 {drift:+.2f} BP")
        block("银行资金 · 近五日", f'DR001 {m["dr001"][-1]:.4f}% · DR007 {m["dr007"][-1]:.4f}%',
              f'2026-11-02 起采用隔夜操作。近五日 DR001 平均相对{escape(m["anchor"])} {a:.2f}% 的偏离为 {drift:+.2f} BP，'
              f'DR007 平均偏离 {seven:+.2f} BP，含期限差。当日公开市场净{"投放" if m["net"] >= 0 else "回笼"} {abs(m["net"])} 亿元，1 年国股大行存单约 {m["cd"]:.4f}%。')
    else:
        block("银行资金", "待核", "缺少同日资金日报。不能沿用上一次政策操作利率。")
    fx = notes.get("offshore")
    if fx:
        block("离岸人民币 · 纽约尾盘", f'USD/CNH {fx["usdcnh"]:.4f}',
              f'美元兑离岸人民币较前日变化 {fx["points"]:+d} 点。香港离岸人民币拆息隔夜 {fx["overnight"]:.5f}%，'
              f'一周 {fx["week"]:.5f}%。纽约数据于北京时间次日可见，不能作为当日 A 股收盘前信号。')
    else:
        block("离岸人民币", "待核", "汇率与离岸拆息需同日查证。")
    summary = "，".join(summaries) if summaries else "宏观数据不足"
    if pe and bonds and len(bonds) >= 61 and diff < 0 and pe["pct"] > 50:
        summary += "。利率对估值有支撑，但估值本身未处在历史低位"
    if fx and bonds and us is not None and cn < us and fx["points"] > 0:
        summary += "。中国十年期利率仍低于美国，离岸人民币单日略走弱，外部条件有待继续观察"
    return summary + "。", '<div class="tiles">' + ''.join(blocks) + '</div>'


def structure(data, values):
    """把原始读数、观测窗口及限制分列。单一估值、几只 ETF 或一期股东名单不能补票。"""
    day = data["date"]
    notes = data["notes"]
    details = []
    gdp, eq = values["gdp"], values["equal"]
    parts = []
    if gdp:
        parts.append(f'沪深北总市值 {gdp["cap"]:.2f} 万亿元 ÷ 上年 GDP {gdp["gdp"]:.2f} 万亿元，'
                     f'供应商比值 {gdp["ratio"]:.2f}%，近十年分位 {gdp["pct"]:.2f}%。')
    if eq:
        parts.append(f'全 A 等权滚动 PE {eq:.2f} 倍（剔除负值和大于 300 倍者）。')
    details.append((day, "".join(parts), "缺同口径等权历史分位，市值比单项只作参照。"))
    ape, bond = values["ape"], values["bond"]
    spread = ""
    if ape and bond:
        y = bond[-1][1]
        spread = (f'沪深静态 PE {ape:.2f} 倍，以盈利公司总市值除以上年总净利润，剔除亏损和暂停上市。'
                  f'100 ÷ {ape:.2f} − {y:.4f} = {100/ape-y:.2f} 个百分点。')
    details.append((day, spread, "静态盈利口径。缺同口径历史均值和两倍标准差区间，不能定极值。"))
    holding = notes.get("holding")
    text = ""
    if holding:
        text = (f'汇金投资、汇金资产和证金在 {holding["stocks"]} 只股票的前十大流通股东中共有 {holding["records"]} 条记录，'
                f'环比未变 {holding["unchanged"]} 条。公告期 {escape(holding["disclosed"])}。')
    details.append((holding["period"] if holding else "季报", text, "二手样本仅覆盖可见持仓，单季变化不足以推断持续增减持。"))
    future = values["if"] or {}
    spot = data["prices"]["sh.000300"][day]
    contracts = []
    for code, price in sorted(future.items()):
        expiry = notes.get("expiry", {}).get(code)
        value = f"{code} 收 {price:,.2f}，现货减期货 {spot-price:+.2f} 点"
        if expiry:
            days = (date.fromisoformat(expiry) - date.fromisoformat(day)).days
            spread = basis(spot, price, days)
            if spread is not None:
                value += f"（余 {days} 天，年化 {spread:+.2f}%）"
        contracts.append(value)
    text = (f"沪深 300 现货 {spot:,.2f}。" + "。".join(contracts[:2]) + "。") if contracts else ""
    old_date = data["sources"].get("if_prev", {}).get("day")
    old_spot = data["prices"]["sh.000300"].get(old_date)
    front = min(future, default=None)
    if old_spot and front in (values.get("if_prev") or {}):
        old_gap = old_spot - values["if_prev"][front]
        text += f"同一近月合约在 {old_date} 的价差为 {old_gap:+.2f} 点。"
    details.append((day, text, "年化为价差除以现货再乘 365 / 剩余自然日。近交割会放大读数，未核实到期日时仅列点差。"))
    etf, prev = values["etf"] or {}, values["etf_prev"] or {}
    detail = "，".join(f"{name}（{code}）{change(etf[code],prev[code]):+.2f}%"
                      for code, name in FUNDS.items() if code in etf and code in prev)
    base_day = data["sources"].get("etf_prev", {}).get("day", "—")
    details.append((base_day + " 至 " + day, "上交所基金份额变化 " + detail + "。" if detail else "",
                    "分产品观察，不还原未披露的 19 只 ETF 加权公式。份额变化也可能涉及拆分和套利。"))
    h = values["hsi"]
    detail = ""
    if h:
        px = h[-1][1]
        ma = mean(x[1] for x in h[-60:])
        detail = (f'收 {px:,.2f}，日涨跌 {change(px,h[-2][1]):+.2f}%，近 20 / 60 个港股交易日'
                  f'分别 {change(px,h[-21][1]):+.2f}% / {change(px,h[-61][1]):+.2f}%。'
                  f'相对 60 日均线 {change(px,ma):+.2f}%。')
    details.append((day, detail, "港股趋势可交叉核对，不能直接映射为 A 股估值高低。"))
    rows = []
    for name, (stamp, fact, caveat) in zip(SIX, details):
        position = data["positions"].get(name)
        tag = position["direction"] if position else "待定"
        if position:
            caveat += (f' <a href="{escape(position["source"])}">{escape(position["rule"])}</a> · '
                      f'可得日 {escape(position["available"])}，有效至 {escape(position["valid_to"])}')
        rows.append(f'<tr><td><b>{name}</b><small>{escape(stamp)}</small></td><td>{fact or "数据不全。"}'
                    f'<small>{caveat}</small></td><td>{tag}</td></tr>')
    return ''.join(rows)
