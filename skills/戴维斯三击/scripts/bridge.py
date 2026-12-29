"""从本地行情复盘股价、每股盈利与估值。用法见同目录上层 SKILL.md。"""
import argparse
from datetime import date
import json
from math import isfinite
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.base import normalize_code
from src.data.research import price_session, last_price
from src.features.industry import implied_profit
from src.reports.html_report import Report, fmt


def positive(s):
    value = float(s)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("须为有限正数")
    return value


def point(data, code, day):
    row = last_price(data, code, day)
    if not row:
        raise ValueError(f"{code} 截至 {day} 没有可用日线")
    d, price, pe = row
    return dict(请求日=str(day), 成交日=str(d), 收盘元=float(price),
                滚动PE=float(pe) if pe is not None else None,
                隐含滚动EPS元=float(price/pe) if pe and pe > 0 else None)


def change(a, b):
    return round(100 * (b / a - 1), 4)


def run(a):
    code = normalize_code(a.stock)
    with price_session(offline=getattr(a, "offline", False)) as data:
        end = point(data, code, a.end or data.end)
        out = dict(股票=code, 期末=end)
        if a.start:
            start = point(data, code, a.start)
            if start["成交日"] >= end["成交日"]:
                raise ValueError("起止点须为两个递增的实际成交日")
            out["期初"] = start
            delta = {"股价": change(start["收盘元"], end["收盘元"])}
            if start["隐含滚动EPS元"] and end["隐含滚动EPS元"]:
                for key in ("隐含滚动EPS元", "滚动PE"):
                    delta[key] = change(start[key], end[key])
            else:
                out["提示"] = "滚动 PE 非正或缺失，略过倍数归因"
            out["变化百分比"] = delta

    # 可选独立财报口径。按当日总股本重算两端 PE，不和供应商分母混乘。
    if a.base or a.final:
        if not (a.start and a.base and a.final):
            raise ValueError("财报归因须同时提供 --start、--base、--final")
        def factors(values, px):
            revenue, profit, shares = values
            return dict(收入亿元=revenue, 归母净利率=profit/revenue,
                        股数亿股=shares, 重算PE=px*shares/profit)
        x, y = factors(a.base, start["收盘元"]), factors(a.final, end["收盘元"])
        out["财报口径"] = dict(期初=x, 期末=y, 变化百分比={k:change(x[k], y[k]) for k in x},
                          股本修正乘数=x["股数亿股"]/y["股数亿股"])
    if a.exit_pe:
        if not a.shares and not a.final:
            raise ValueError("反推须给出期末总股数 --shares，单位亿股")
        if a.final and a.shares and a.final[2] != a.shares:
            raise ValueError("两处期末股数不一致")
        shares = a.shares or a.final[2]
        price = end["收盘元"]
        eps = end["隐含滚动EPS元"]
        base = a.final[1] if a.final else (eps * shares if eps else 0)
        out["反推假设"] = dict(年数=a.years, 年化价格回报百分比=a.annual_pct,
                          股数亿股=shares, 期末市值亿元=price*shares,
                          基期归母来源="财报输入" if a.final else "按行情PE估算" if eps else "缺失")
        out["反推"] = []
        for pe in a.exit_pe:
            row = implied_profit(market_cap=price*shares, exit_pe=pe, years=a.years,
                                 annual_return=a.annual_pct/100, base_profit=base)
            out["反推"].append(dict(退出PE=pe, 所需归母亿元=round(row["required_profit"],4),
                                  所需EPS元=round(row["required_profit"]/shares,4),
                                  归母年化增速百分比=round(row["cagr"]*100,2) if base else None))
    return out


def save_html(data):
    end = data["期末"]
    day = end["成交日"]
    points = [data[k] for k in ("期初","期末") if k in data]
    delta = data.get("变化百分比", {})
    lead = f"{day} 收盘 {fmt(end['收盘元'])} 元。"
    if delta:
        lead += f"区间股价变化 {fmt(delta['股价'],'%')}。"
        if "滚动PE" in delta:
            eps, pe = delta["隐含滚动EPS元"], delta["滚动PE"]
            lead += f"隐含滚动每股盈利变化 {fmt(eps,'%')}，滚动市盈率变化 {fmt(pe,'%')}。"
            if eps*pe < 0:
                lead += "盈利和估值变动方向相反。"
        else:
            lead += data["提示"]
    doc = Report("戴维斯三击 · 盈利与估值", f"{data['股票']}  /  {day}", lead)
    doc.table("行情与隐含盈利", ["请求日","成交日","收盘价（元）","滚动 PE（倍）","隐含 EPS（元）"],
              [(x["请求日"], x["成交日"], fmt(x["收盘元"]), fmt(x["滚动PE"]),
                fmt(x["隐含滚动EPS元"], digits=4)) for x in points],
              "本地 BaoStock 不复权日线。隐含 EPS 由收盘价除以滚动 PE 得出，需另查报表核实。"
              "股价变化未计分红和税费，遇股本变动应复核每股口径。")
    if "财报口径" in data:
        f = data["财报口径"]
        doc.table("按输入财报及股本重算", ["时点","TTM 营收（亿元）","归母净利率","总股数（亿股）","PE（倍）"],
                  [(t,fmt(f[t]["收入亿元"]),fmt(f[t]["归母净利率"]*100,"%"),
                    fmt(f[t]["股数亿股"],digits=4),fmt(f[t]["重算PE"])) for t in ("期初","期末")],
                  f"股本修正乘数为 {fmt(f['股本修正乘数'],digits=4)}。重算 PE 与行情源的分母可能不同。")
    if "反推" in data:
        a = data["反推假设"]
        doc.table("按观察日价格反推盈利门槛", ["退出 PE（倍）","所需归母（亿元）","所需 EPS（元）","归母年化增速"],
                  [(fmt(r["退出PE"]),fmt(r["所需归母亿元"]),fmt(r["所需EPS元"],digits=4),
                    fmt(r["归母年化增速百分比"],"%")) for r in data["反推"]],
                  f"观察日市值 {fmt(a['期末市值亿元'])} 亿元，股数 {fmt(a['股数亿股'],digits=4)} 亿股，"
                  f"期限 {a['年数']:g} 年，要求年化价格回报 {fmt(a['年化价格回报百分比'],'%')}。"
                  f"基期归母来源为{a['基期归母来源']}。假设股数不变且不计分红，退出倍数为情景参数。")
    return doc.save(Path("davis") / data["股票"] / day, "盈利与估值")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true", help="仅使用已有行情")
    p.add_argument("--stock", required=True)
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    for key in ("--base", "--final"):
        p.add_argument(key, nargs=3, type=positive, metavar=("TTM收入亿元","TTM归母亿元","总股数亿股"))
    p.add_argument("--shares", type=positive, help="观察日总股数，亿股")
    p.add_argument("--exit-pe", nargs="+", type=positive)
    p.add_argument("--years", type=positive, default=1)
    p.add_argument("--annual-pct", type=float, default=0, help="年化价格回报百分数，10 表示 10%%")
    try:
        result = run(p.parse_args())
        print(save_html(result), file=sys.stderr)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))
