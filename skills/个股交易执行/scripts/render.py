"""离线单股预案。价格与图按同一观察日计算，成交量保留原始股数。"""
from html import escape
from pathlib import Path
from statistics import fmean
from src.reports.html_report import Report, fmt


RULES = [
    ("上交所交易规则", "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml"),
    ("深交所交易规则", "https://www.szse.cn/lawrules/rule/trade/current/t20260424_620190.html"),
]


class Plan(Report):
    style = Report.style + """
    main{max-width:960px}header{background:#123748}header p{color:#e0f4f2}
    h2{margin-bottom:8px}p{line-height:1.8}section{break-inside:avoid}
    .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,192px),1fr));gap:10px}
    .tiles div{background:#eff5f7;border-radius:9px;padding:12px;font-size:13px;color:#4c6576}
    b{display:block;color:#103a4d;font-size:19px;font-variant-numeric:tabular-nums}
    svg{display:block;width:100%;height:auto}.legend{font-size:13px;color:#50677c}
    .notice{color:#82451e;background:#fff6eb;border:1px solid #f4d9ba}
    .notice h2{color:#763b21}.notice:empty{display:none}
    @media(max-width:560px){.tiles{grid-template-columns:1fr 1fr}b{font-size:16px}.tiles div{padding:9px}}
    """
    def tiles(self, title, entries):
        body = "".join(f"<div>{escape(k)}<b>{escape(v)}</b>{escape(note)}</div>" for k,v,note in entries)
        self.parts.append(f'<section><h2>{escape(title)}</h2><div class="tiles">{body}</div></section>')


def zone(z):
    return f'{z["下沿"]:.2f}–{z["上沿"]:.2f} 元'


def chart(doc,bars,x):
    """右侧刻度用观察日元/股。突破线从首次越过时才画出，待突破只标末端。"""
    start = max(0,len(bars)-45)
    tail = bars[start:]
    band = x["突破"] or x["参考区"]
    a,b = band["下沿"],band["上沿"]
    means = {i:fmean(v.c for v in bars[start+i-19:start+i+1]) for i in range(len(tail)) if start+i>=19}
    high = max(b,max(j.h for j in tail),*means.values())
    low = min(a,min(j.l for j in tail),*means.values())
    step = 700/len(tail)
    py = lambda v: 20+236*(high-v)/max(high-low,.01)
    px = lambda i: 12+(i+.5)*step
    parts = ['<svg viewBox="0 0 802 372" role="img" aria-label="日 K、20 日均线、参考突破带与成交量">'
             '<g font-size="17" fill="#455d74">']
    for n in range(5):
        price = high-n*(high-low)/4
        y = py(price)
        parts.append(f'<path d="M12 {y:.1f}h700" stroke="#dae6ed"/>'
                     f'<text x="722" y="{y+6:.1f}">{price:.2f}</text>')
    volume = max(t.volume for t in tail)
    ma = []
    for i,t in enumerate(tail):
        color = "#bd443a" if t.c>t.o else "#087968" if t.c<t.o else "#55657a"
        cx = px(i)
        v = 54*t.volume/volume
        parts.append(f'<g fill="{color}"><title>{t.day}　开 {t.o:.2f}　高 {t.h:.2f}　低 {t.l:.2f}　收 {t.c:.2f}　成交 {t.volume:,} 股</title>'
                     f'<path d="M{cx:.1f} {py(t.l):.1f}V{py(t.h):.1f}" stroke="{color}" stroke-width="1.5"/>'
                     f'<rect x="{cx-.31*step:.1f}" y="{min(py(t.o),py(t.c)):.1f}" width="{.62*step:.1f}" height="{max(1.5,abs(py(t.c)-py(t.o))):.1f}"/>'
                     f'<rect x="{cx-.31*step:.1f}" y="{332-v:.1f}" width="{.62*step:.1f}" height="{v:.1f}" opacity=".65"/></g>')
        if i in means:
            ma.append(f"{cx:.1f},{py(means[i]):.1f}")
    if ma:
        parts.append(f'<polyline points="{" ".join(ma)}" stroke="#3568c7" stroke-width="2.4" fill="none"/>')
    i = next((k for k,t in enumerate(tail) if str(t.day)==band.get("突破日")),len(tail)-1)
    left = px(i)-step/2
    parts.append(f'<rect x="{left:.1f}" y="{py(b):.1f}" width="{712-left:.1f}" height="{max(2,py(a)-py(b)):.1f}" fill="#e49a2c" fill-opacity=".3" stroke="#bf7818"/>')
    for i in (0,len(tail)//2,len(tail)-1):
        left = min(658,max(10,px(i)-23))
        parts.append(f'<text x="{left:.0f}" y="359">{tail[i].day:%m-%d}</text>')
    parts.append('</g></svg>')
    doc.parts.append('<section><h2>价格与成交量</h2>'+"".join(parts)+
                     f'<p class="legend">{tail[0].day} 至 {tail[-1].day}　右轴为元/股。红涨绿跌按开收盘比较。'
                     f'蓝线为 MA20，金色框为{band["类型"]}参考带 {zone(band)}。下方为成交量，最高柱 {volume/10000:,.1f} 万股。</p></section>')


def describe(doc,x):
    z = x["前高区"]
    levels = []
    for k in ("支撑","压力"):
        v = x[k]
        levels.append((k+"带",zone(v) if v else "未确认",
                       f'{len(v["触及日"])} 次反转 · 最近 {v["触及日"][-1]}' if v else "未找到两次相近反转"))
    levels.extend([("前 20 日最低价",fmt(x["前低"]," 元"),"不含观察日"),
                   ("滚动"+z["类型"],zone(z),f'分离触及 {z["触及次数"]} 次')])
    doc.tiles("前高与支撑压力",levels)
    line = x["下降连线"]
    trend = (f'以 {line["日期"][0]} 和 {line["日期"][1]} 的高点连线，今日投影 {line["今日投影"]:.2f} 元，'
             +("收盘已上穿。" if line["收盘上穿"] else "收盘未上穿。")) if line else "尚无满足条件的下降连线。"
    e = x["突破"]
    if e:
        state = (f'{e["突破日"]} 首次收盘越过{e["类型"]}，固定区间为 {zone(e)}，'
                 f'当日成交量为此前 20 日中位数的 {e["突破量比"]:.2f} 倍。'
                 + (f'首次回踩在 {e["首次回踩"]}。' if e["首次回踩"] else "")
                 + (f'{e["失守日"]} 收盘已跌破下沿，原结构失效。' if e["失守日"] else
                    f'目前连续 {e["连续站上"]} 日收在上沿之上。'))
        doc.section("突破跟踪 · "+e["状态"], state, trend,
                    "滚动前高随窗口变化，跟踪中的原突破带保持原始基准。两者可同时存在。")
    else:
        doc.section("突破跟踪 · 等待收盘越过",f'最近 10 日未观察到合格的收盘突破。'
                    f'当前参照 {z["起点"]} 至 {z["终点"]}，上沿 {z["上沿"]:.2f} 元。',trend)


def actions(doc,d):
    x, plan, pos = d["指标"], d["计划"], d["持仓"]
    band = x["参考区"]
    lo, hi = band["下沿"],band["上沿"]
    last = x["收盘"]
    notes = []
    if pos["持有"]:
        if pos["成本"]:
            gain = (last/pos["成本"]-1)*100
            cash = f'，按 {pos["股数"]:,} 股估算浮动盈亏 {(last-pos["成本"])*pos["股数"]:+,.2f} 元' if pos["股数"] else ""
            notes.append(f'持仓成本 {pos["成本"]:.2f} 元，当前浮动收益率 {gain:+.2f}%{cash}。不含额外费用，成本仅用于记账。')
        if pos["失效线"]:
            line = pos["失效线"]
            dist = (last-line)*pos["股数"] if pos["股数"] else None
            notes.append(f'原收盘失效线 {line:.2f} 元，收盘低于该线时优先复核退出。'
                         +(f'现价回落到该线对应市值减少 {dist:,.2f} 元，跳空可能扩大损失。' if dist is not None and dist>0 else ""))
        else:
            notes.append("未提供原失效线。以下只检验技术结构，不能替代建仓时的风险约束。")
        ref = x["支撑"]["下沿"] if x["支撑"] else x["前低"]
        notes.append(f'防守复核位 {ref:.2f} 元。'+("收盘已经跌破，" if last<ref else "若收盘跌破，")+
                     "先核对原持仓依据，再评估下一交易日减仓或退出。不因价格低于成本机械补仓。")
        if pos["失效线"] and last<pos["失效线"]:
            notes.append("本次优先处理已经触发的失效条件。下一交易日核对可卖数量和交易限制，未成交部分保持风险跟踪。")
            doc.section("执行预案 · 已有持仓",*notes)
            return
        if x["突破"] and not x["突破"]["失守日"]:
            notes.append(f'若原交易依据是本轮突破，收盘跌回 {lo:.2f} 元以下即失效。回踩带内先等重新站稳。')
        if x["压力"]:
            notes.append(f'若进入 {zone(x["压力"])} 压力带后又收在下沿以下，复核分批止盈条件。若站稳上沿，等待新支撑确认。')
        else:
            notes.append("上方缺少可核实的重复压力。若收盘跌回 MA20 下方，复核利润保护安排，不外推目标价。")
        notes.append("若价格结构仍完整且没有触发原风控条件，继续按收盘复核。未给新增预算，计划不安排加仓或日内回转。")
    else:
        checks = plan["确认条件"]
        labels = ["连续两日收在上沿以上","突破日量比至少 1.20 倍","站上上行 MA20","观察区间有空间"]
        notes.append("　".join(("✓ " if ok else "○ ")+key for key,ok in zip(labels,checks.values(),strict=True)))
        if plan["可观察区间"]:
            a,b = plan["可观察区间"]
            notes.append(f'下一交易日开盘若在 {a:.2f}–{b:.2f} 元内，核实公告、可交易性和风险预算后才考虑限价试仓。'
                         "跳空超出区间、交易受限或未成交均放弃本次，不追价。")
            notes.append(f'以区间上限估算，至结构下沿每股相差 {b-lo:.2f} 元，'
                         f'约占入场价 {(b-lo)/b:.2%}。这是价格距离，实际损失还受跳空、费用和流动性影响。')
        elif plan["破坏信号"]:
            refs = [x["前低"]]
            if x["支撑"]:
                refs.append(x["支撑"]["下沿"])
            if x["突破"] and x["突破"]["失守日"]:
                refs.append(x["突破"]["下沿"])
                notes.append(f'已取消的突破带为 {zone(x["突破"])}。上面的确认项针对新计划，旧量能已经清零。')
            lost = sorted(v for v in refs if v>last)
            notes.append("下一交易日不安排新仓。" +
                         (f"先观察收盘能否收复 {lost[0]:.2f} 元。" if lost else "等待新结构。")+
                         "收复只解除该价位的失守警报。重新建立突破、量能和趋势条件后再评估。")
            doc.section("执行预案 · 空仓",*notes)
            return
        elif not checks["参考区有空间"]:
            notes.append("下一交易日不安排新仓。按压力和常规限价约束，当前没有满足条件的区间，等待重新评估。")
            doc.section("执行预案 · 空仓",*notes)
            return
        else:
            notes.append(f'下一交易日不安排新仓。跟踪 {hi:.2f} 元上沿，回踩区内先观察。'
                         "须在后续收盘重新运行，低量突破即使延续也不补记为放量突破。")
            doc.section("执行预案 · 空仓",*notes)
            return
        notes.append(f'若按该突破建仓，之后收盘低于 {lo:.2f} 元时原依据失效，下一可交易日复核退出。'
                     "进入上方压力带后若不能站稳，复核止盈。未实际成交不建立持仓。")
        notes.append(f'更高一档压力参考为 {plan["上方参照"]:.2f} 元。' if plan["上方参照"] else
                     "缺少更高一档重复压力参考，无法据此估算目标收益。")
    doc.section("执行预案 · "+("已有持仓" if pos["持有"] else "空仓"),*notes)


def report(d,bars):
    folder = Path("execution") / d["行情日"]
    name = d["简称"]+" "+d["代码"][-6:]
    title = "个股交易执行 · "+name
    meta = d["行情日"]+"　/　沪深日线　/　"+("离线复盘" if d["离线"] else "收盘研究")
    header = d.get("缺口") or d["计划"]["状态"]+"。"+d["计划"]["解释"]
    doc = Plan(title,meta,header)
    if d["行情日"]!=d["请求截止"]:
        doc.parts.append(f'<section class="notice"><h2>核对日期</h2>请求截至 {d["请求截止"]}，可用完整行情截至 {d["行情日"]}。'
                         '以下若有计划，仅作该观察日的复盘。请确认休市或缓存滞后情况。</section>')
    if not bars:
        doc.section("暂停判断","不使用停牌前价格替代本日数据，不给出入场或退出区间。")
        return doc.save(folder,title)
    x, ctx, plan = d["指标"],d["对照"],d["计划"]
    doc.tiles("收盘快照",[("收盘价",fmt(x["收盘"]," 元"),f'较昨收 {x["涨跌幅"]:+.2f}%'),
                         ("开盘价",fmt(x["开盘"]," 元"),f'收盘较开盘 {x["日内变化"]:+.2f}%'),
                         ("20 日均价",fmt(x["MA20"]," 元"),"较五日前上行" if x["均线上行"] else "未高于五日前"),
                         ("当日成交量比",fmt(x["量比"]," 倍"),f'14 日平均真实波幅 {x["ATR"]:.2f} 元')])
    actions(doc,d)
    chart(doc,bars,x)
    describe(doc,x)
    background = [f'沪深等权近 5 日 {ctx["市场五日"]:+.2f}%。']
    if "行业" in ctx:
        background.append(f'申万三级 · {ctx["行业"]} {ctx["行业代码"]}，固定名单日期 {ctx["名单日"]}。'
                          +("名单晚于行情日，可能存在事后成分偏差，仅供对照。" if ctx["名单晚于行情"] else ""))
    if ctx["同业可比"]:
        background.append(f'近 5 日个股 {ctx["个股五日"]:+.2f}%，剔除本股的行业等权 {ctx["同伴五日"]:+.2f}%，'
                          f'相差 {ctx["个股五日"]-ctx["同伴五日"]:+.2f} 个百分点，每日至少 {ctx["最少同伴"]} 家同伴。')
    else:
        background.append("缺少唯一行业归属或可比同伴不足 5 家，跳过同业判断。")
    doc.section("同业与风险复核",*background,*plan["提醒"],*plan["破坏信号"])
    doc.section("口径与执行边界",
                f'采用 {d["有效日"]} 个连续交易日，按前收衔接到观察日价格，成交量比为当日股数除以前 20 日中位数。'
                '近 60 日局部高低点需左右各两日确认，至少两次相近反转才给出价格带。'
                '突破带宽取此前 14 日平均真实波幅的 35%。',
                "规则用于条件分析，尚未验证收益。已有持仓优先核对原计划。盘后确认，最早下一交易日再处理，"
                "不假设能按开盘价或止损价成交。普通 A 股当日新买部分当天不卖。遇除权、停牌、涨跌停或重要公告先重新核实。"
                "日线不判定集合竞价过程、分时回封、资金身份和交易动机。",links=RULES)
    return doc.save(folder,title)
