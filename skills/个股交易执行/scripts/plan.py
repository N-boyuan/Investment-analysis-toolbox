"""单股收盘执行预案。根目录运行 python skills/个股交易执行/scripts/plan.py --code 002080 [--held --cost 20 --shares 500 --stop 18] [--offline]。"""
import argparse
from dataclasses import replace
from datetime import date
import json
from math import floor, isfinite, prod
from pathlib import Path
from statistics import fmean
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.base import normalize_code
from src.data.board_members import published_members
from src.data.research import market_window, market_session, read_stocks, completed_day
from src.features.limits import limits
from skills.个股交易执行.scripts import levels, render


def industry(code):
    """固定申万三级名单只用于背景对照。名单缺失或归属不唯一时关闭同业判断。"""
    try:
        groups = published_members("sw3")
    except (OSError,ValueError,KeyError):
        return None
    found = [(key,b) for key,b in groups.items() if code[-6:] in b["codes"]]
    if len(found) != 1:
        return None
    key, group = found[0]
    peers = {normalize_code(c) for c in group["codes"] if c.startswith(("0","3","6"))} - {code}
    return dict(名称=group["name"],编号=key,名单日=group["day"],同伴=peers)


def compound(changes):
    return 100*(prod(1+x/100 for x in changes)-1)


def comparison(history, code, group, market, day):
    result = dict(市场五日=compound(market[-5:]),同业可比=False,连续掉队=False)
    if not group:
        return result
    result.update(行业=group["名称"],行业代码=group["编号"],名单日=group["名单日"],
                  名单晚于行情=group["名单日"]>str(day))
    stock, peers, counts = [], [], []
    for row in history[-5:]:
        sample = [float(b.change_pct) for c,b in row.items() if c in group["同伴"]]
        if code not in row or len(sample)<5:
            return result
        counts.append(len(sample))
        stock.append(float(row[code].change_pct))
        peers.append(fmean(sample))
    result.update(同伴五日=compound(peers),个股五日=compound(stock),最少同伴=min(counts),
                  同业可比=True,连续掉队=all(a<=0 and b>0 for a,b in zip(stock[-2:],peers[-2:])))
    return result


def decide(x, context, position, blocked, next_bounds=None):
    """价位破坏优先于相对强弱。次日区间仅在所有收盘条件成立时有效。"""
    last, zone, event = x["收盘"], x["参考区"], x["突破"]
    upper, lower = zone["上沿"], zone["下沿"]
    risk_line = position["失效线"]
    holding = position["持有"]
    signals, warnings = [], []
    stop_break = risk_line is not None and last < risk_line
    fail = bool(event and event["状态"]=="跌回原区间")
    active = event if not fail else None
    if last<x["前低"]:
        signals.append("收盘跌破此前 20 日最低价")
    if x["支撑"] and last<x["支撑"]["下沿"]:
        signals.append("收盘跌破最近确认支撑带")
    if fail:
        signals.append("此前突破已失守，原突破计划取消")
    if context["连续掉队"]:
        warnings.append("连续两日同伴上涨而个股不涨，核查公司事件及相对弱势。")
    if context["同业可比"] and context["同伴五日"]<0 and context["市场五日"]<0:
        warnings.append("行业同伴与市场近五日同时下跌，复核系统性压力。")
    if x["开盘缺口"]>0 and x["涨跌幅"]<0:
        warnings.append("开盘高于昨收，收盘低于昨收，盘初优势未保持。")
    if x["开盘缺口"]<0 and x["涨跌幅"]>0:
        warnings.append("低开后收复昨收，只有收盘证据。")
    if x["最高"]>x["前高区"]["上沿"]>=last:
        warnings.append("盘中越过前高但收盘未保持，不能计作收盘突破。")
    if x["下降连线"] and x["下降连线"]["收盘上穿"]:
        warnings.append("收盘穿越下降连线，仍需独立检查前高与成交量。")
    if blocked:
        warnings.append("风险标记异常或波幅不足，只做观察，先核对交易状态。")

    # 追价上限与风险边界在观察日固定。遇到更近的上方压力时，主动缩窄区间。
    low = round(upper+.01,2)
    cap = upper+.5*x["ATR"]
    ceiling = x["上方压力下沿"]
    if ceiling is not None:
        cap = min(cap,(ceiling+1.5*lower)/2.5)
    cap = floor(cap*100+1e-7)/100
    if next_bounds and not holding and active:
        # 特殊交易日和除权日无法事先确定。常规估算也不可达时，不给虚假的次日执行区间。
        floor_price, ceiling_price = next_bounds
        if cap>=low and (cap<floor_price or low>ceiling_price):
            warnings.append(f"按常规限价估算，下一交易日参考范围为 {floor_price:.2f}–{ceiling_price:.2f} 元，"
                            "与突破观察区间不相交。除权和交易状态变化需另行核实。")
        low, cap = max(low,floor_price), min(cap,ceiling_price)
    checks = dict(连续两日站上=bool(active and active["连续站上"]>=2),
                  突破日量比达标=bool(active and active["突破量比"]>=1.2),
                  站上上行均线=last>x["MA20"] and x["均线上行"],
                  参考区有空间=cap>=low and lower>0)
    right = all(checks.values()) and not blocked and not signals
    if stop_break:
        action, why = "复核退出", "收盘已跌破你给出的失效线，优先按原风险约束处理可卖持仓。"
    elif holding:
        if signals:
            action, why = "复核减仓或退出", "。".join(signals)+"。若持有依据正是该结构，按原计划处理。"
        elif blocked:
            action, why = "暂停新增，核对交易限制", "先核实风险状态和可卖数量。"
        elif last<x["MA20"] or context["连续掉队"]:
            action, why = "持仓复核", "价格趋势或同业表现转弱，先核实原持仓理由，暂不增加风险。"
        elif x["压力"] and last>=x["压力"]["下沿"]:
            action, why = "进入压力带", "先核对原止盈计划，若收盘无法站上压力带，复核减仓条件。"
        else:
            action, why = "持有观察", "当前结构未触发退出复核条件，继续跟踪支撑与原失效线。"
    elif blocked:
        action, why = "仅观察", "当前交易条件还需核实。"
    elif signals:
        action, why = "暂缓入场", "。".join(signals)+"。先看关键价位能否收复。"
    elif right:
        action, why = "限价区间观察", "收盘确认和量价条件均满足。只考虑次日开盘落入预设区间且具备成交条件的情形。"
    elif not checks["参考区有空间"]:
        action, why = "暂缓入场", "考虑上方压力和次日常规限价后，没有符合约束的观察区间。"
    else:
        missing = [label for key,label in (("连续两日站上","连续两次收盘高于突破带"),
                   ("突破日量比达标","突破日成交量达到此前中位数的 1.2 倍"),
                   ("站上上行均线","收盘站上正在上行的 MA20")) if not checks[key]]
        action, why = "等待确认", "仍需满足以下条件。"+"、".join(missing)+"。"

    # 对持仓只展示持仓合同里的风险线或图形参考，不套用未持仓的入场价格。
    return dict(状态=action,解释=why,确认条件=checks,提醒=warnings,破坏信号=signals,
                可观察区间=[low,cap] if right and not holding else None,
                结构下沿=lower if active else None,上方参照=ceiling,
                已失效下沿=event["下沿"] if fail else None)


def collect(data, args):
    code = normalize_code(args.code.strip())
    days, _, market = market_window(data,args.day)
    group = industry(code)
    history, names = read_stocks(data, days, {code} | (group["同伴"] if group else set()))
    bars = levels.adjusted([g.get(code) for g in history])
    position = dict(持有=bool(args.held or args.cost or args.shares or args.stop),
                    成本=args.cost,股数=args.shares,失效线=args.stop)
    info = dict(代码=code,简称=names.get(code) or code[-6:],行情日=str(days[-1]),
                请求截止=str(args.day or completed_day()),有效日=len(bars),持仓=position,
                离线=args.offline)
    if len(bars)<31:
        info["缺口"] = ("观察日缺少有效成交，先核对上市、停牌、退市和数据覆盖。" if not bars else
                      f"仅有 {len(bars)} 日连续有效行情，至少需要 31 日。停牌前后不拼接。")
        return info,[]
    info["指标"] = x = levels.analyse(bars)
    info["对照"] = context = comparison(history,code,group,market,days[-1])
    current = history[-1][code]
    blocked = current.st is not False or x["ATR"]<.01
    # 仅在没有风险标记且正常限价的假设下，以最新收盘估算次日可达范围。
    bounds = None if blocked else tuple(map(float,limits(replace(current,preclose=current.close_raw))))
    info["计划"] = decide(x,context,position,blocked,bounds)
    return info,bars


def positive(s):
    v = float(s)
    if not isfinite(v) or v <= 0 or v != round(v,2):
        raise argparse.ArgumentTypeError("请输入正数，价格最多两位小数")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--code",required=True,help="沪深 A 股六位代码")
    p.add_argument("--held",action="store_true",help="已有持仓，以下任一持仓参数也会启用此模式")
    p.add_argument("--cost",type=positive,help="实际持仓成本，元/股")
    p.add_argument("--shares",type=int,help="实际持仓股数")
    p.add_argument("--stop",type=positive,help="用户原计划的收盘失效线，元/股")
    p.add_argument("--day",type=date.fromisoformat,help="观察截止日 YYYY-MM-DD")
    p.add_argument("--offline",action="store_true",help="仅读完整本地行情日")
    args = p.parse_args()
    if args.shares is not None and args.shares<=0:
        p.error("持仓股数必须大于零")
    try:
        normalize_code(args.code.strip())
        with market_session(args.day,offline=args.offline) as data:
            info, bars = collect(data,args)
        print(render.report(info,bars),file=sys.stderr)
        def compact(v):
            if isinstance(v,dict):
                return {k:compact(z) for k,z in v.items()}
            return round(v,5) if isinstance(v,float) else v
        print(json.dumps(compact(info),ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
