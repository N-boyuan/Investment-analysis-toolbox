"""收盘后的价位与状态判定。所有事件按日递推，信号日之后的价格不参与当日判定。"""
from dataclasses import dataclass
from statistics import fmean, median
from datetime import date


@dataclass(frozen=True)
class Bar:
    day: date
    o: float
    h: float
    l: float
    c: float
    prev: float
    volume: int


def adjusted(rows):
    """以前收衔接过往价格，统一到观察日每股价格。停牌、缺报、非法行情均中断序列。"""
    out, factor, next_prev = [], 1., None
    for b in reversed(rows):
        if b is None or not b.trading or not b.volume:
            break
        raw = (b.open_raw, b.high, b.low, b.close_raw, b.preclose)
        if not all(v and v > 0 for v in raw) or not (b.low <= min(b.open_raw,b.close_raw)
                                                    <= max(b.open_raw,b.close_raw) <= b.high):
            break
        if next_prev:
            factor *= next_prev / float(b.close_raw)
        out.append(Bar(b.day, *(float(v)*factor for v in raw), b.volume))
        next_prev = float(b.preclose)
    return out[::-1]


def atr(bars):
    """14 日平均真实波幅，采用简单平均。"""
    return fmean(max(b.h,b.prev)-min(b.l,b.prev) for b in bars[-14:])


def pivots(bars, side):
    """截至传入末日已有两根右侧线确认、且发生明显反向波动的局部极值。"""
    peaks = []
    for i in range(max(2,len(bars)-60),len(bars)-2):
        price = getattr(bars[i], side)
        window = [getattr(x,side) for x in bars[i-2:i+3]]
        move = (price-min(x.l for x in bars[i+1:i+3]) if side=="h" else
                max(x.h for x in bars[i+1:i+3])-price)
        if price == (max if side=="h" else min)(window) and move >= max(.01,atr(bars[:i+1])):
            peaks.append((i,price))
    return peaks


def zones(bars, side, width):
    """仅合并邻近且相隔至少三日的反转点，重复触及才构成价格带。"""
    found = []
    marks = pivots(bars,side)
    for i,p in marks:
        hits = [(i,p)]
        for j,v in marks:
            if j >= hits[-1][0]+3 and abs(v-p) <= width:
                hits.append((j,v))
        if len(hits) >= 2:
            prices = [v for _,v in hits]
            found.append(dict(下沿=round(min(prices)-width/4,2),上沿=round(max(prices)+width/4,2),
                              触及日=[str(bars[k].day) for k,_ in hits]))
    return found


def trend_line(bars):
    # 仅提示穿过下降连线。必须在昨天之前已确认两点，避免随当天走势事后连线。
    highs = pivots(bars[:-1],"h")
    if len(highs)<2:
        return None
    j,q = highs[-1]
    prev = next(((i,p) for i,p in reversed(highs[:-1]) if j-i>=3),None)
    if prev is None or prev[1]<=q or len(bars)-1-j>20:
        return None
    i,p = prev
    slope = (q-p)/(j-i)
    line = lambda k: q+slope*(k-j)
    if any(bars[k].c>line(k) for k in range(j+1,len(bars)-1)):
        return None
    level = round(line(len(bars)-1),2)
    if level <= 0:
        return None
    return dict(日期=[str(bars[i].day),str(bars[j].day)],今日投影=level,收盘上穿=bars[-1].c>level)


def anchor(bars):
    """只看信号日前 20 根，确定突破区间。其后保留原锚，避免每天抬高门槛。"""
    window = bars[-20:]
    top, bottom = max(b.h for b in window), min(b.l for b in window)
    width = max(0.01, .35*atr(window))
    hits = []
    for i,b in enumerate(window):
        if b.h >= top-width and (not hits or i-hits[-1]>=3):
            hits.append(i)
    box = top/bottom <= 1.15 and len(hits)>=2
    return dict(上沿=round(top,2),下沿=round(max(.01,top-width),2),
                类型="箱体上沿" if box else "20 日前高",触及次数=len(hits),
                起点=str(window[0].day),终点=str(window[-1].day))


def volume_ratio(bars):
    return bars[-1].volume/median(b.volume for b in bars[-21:-1])


def breakout(bars):
    """逐日跟踪有效突破。锚定十个交易日，不把窗口内的更高收盘回填为首次突破。"""
    event = None
    for i in range(20,len(bars)):
        b = bars[i]
        if event and i-start>=10:
            event = None
        if not event or event["状态"]=="跌回原区间":
            zone = anchor(bars[:i])
            if b.c > zone["上沿"]:
                start = i
                event = dict(**zone,突破日=str(b.day),突破量比=volume_ratio(bars[:i+1]),
                             状态="首次越过",连续站上=1,首次回踩=None,失守日=None)
            continue
        if b.c < event["下沿"]:
            event.update(状态="跌回原区间",失守日=str(b.day),连续站上=0)
            continue
        if b.l <= event["上沿"] and event["首次回踩"] is None:
            event["首次回踩"] = str(b.day)
        event["连续站上"] = event["连续站上"]+1 if b.c>event["上沿"] else 0
        if b.c<=event["上沿"]:
            event["状态"] = "回踩区内"
        elif event["连续站上"]<2:
            event["状态"] = "重新站上待确认"
        else:
            event["状态"] = "回踩后站稳" if event["首次回踩"] else "连续站稳"
    return event


def analyse(bars):
    if len(bars)<31:
        raise ValueError("至少需要 31 个连续有效交易日")
    b, prior = bars[-1], bars[:-1]
    width = max(.02, .5*atr(prior))
    # 按昨日收盘选支撑，保留今日刚跌穿的价位。压力带分为现价附近和突破之后两种口径。
    supports = [z for z in zones(prior,"l",width) if 0<z["下沿"]<=b.prev]
    support = max(supports,key=lambda z:z["下沿"],default=None)
    resistance = zones(prior,"h",width)
    overhead = min((z for z in resistance if z["上沿"]>=b.c),key=lambda z:z["下沿"],default=None)
    event = breakout(bars)
    trigger = event if event and event["状态"]!="跌回原区间" else anchor(prior)
    ceiling = min((z["下沿"] for z in resistance if z["上沿"]>trigger["上沿"]
                   and z["上沿"]>=b.c),default=None)
    ma = fmean(v.c for v in bars[-20:])
    ma_old = fmean(v.c for v in bars[-25:-5])
    return dict(收盘=b.c,开盘=b.o,涨跌幅=100*(b.c/b.prev-1),日内变化=100*(b.c/b.o-1),
                开盘缺口=100*(b.o/b.prev-1),最低=b.l,最高=b.h,量比=volume_ratio(bars),
                MA20=ma,均线上行=ma>ma_old,ATR=atr(bars),支撑=support,压力=overhead,
                前低=round(min(x.l for x in prior[-20:]),2),前高区=anchor(prior),
                下降连线=trend_line(bars),突破=event,参考区=trigger,上方压力下沿=ceiling)
