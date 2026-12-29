"""申万三级行业收盘复盘。默认输出前五及标的梯队，--board 名称或代码查看单行业，--day 指定截止日。"""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from html import escape
from datetime import date
import json
from math import fsum, prod
from pathlib import Path
from statistics import fmean, median
import sys



ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from skills.板块情绪和标的梯队.scripts import evidence, lifecycle
from src.data.base import normalize_code
from src.data.research import market_session, market_window, read_stocks, trading_rows
from src.features.limits import limits
from src.features.market_history import med, percent
from src.reports.html_report import Report, fmt
from src.data.board_members import published_members


def members(board):
    """个股池与成交占比分母统一限沪深。"""
    return {normalize_code(c) for c in board["codes"] if c.startswith(("0","3","6"))}


def industries():
    """以申万三级目录为白名单。名称和代码均在过滤后匹配，禁止跨层级回退。"""
    valid = published_members("sw3")
    if not valid:
        raise ValueError("缺少申万三级行业成分名单，请检查 website/boards.js")
    return valid


def select_board(boards, query):
    query = query.strip()
    keys = [k for k,b in boards.items() if query in (k,b["name"])]
    if len(keys) != 1:
        matches = [k+" "+b["name"] for k,b in boards.items() if query.lower() in b["name"].lower()]
        raise ValueError("仅支持申万三级行业，请指定唯一名称或代码。匹配项 " + str(matches[:20]))
    return keys[0]


def compound(values):
    return 100*(prod(1+r/100 for r in values)-1) if values and None not in values else None


def avg(values):
    values = list(values)
    return fmean(values) if values else None


def excess(x, y):
    return x-y if x is not None and y is not None else None


def drawdown(changes):
    level = high = 1
    worst = 0
    for r in changes:
        level *= 1+r/100
        high = max(high, level)
        worst = min(worst, 100*(level/high-1))
    return worst


def peer_ranks(data, days, peers, selected):
    # 同层级、同一沪深等权基准，按五日收益排序与按超额排序相同。
    if not peers:
        return []
    prices = defaultdict(dict)
    for d,c,r,_,_ in trading_rows(data, days[-9:]):
        prices[d][c] = r
    result = []
    for i in range(len(days)-5,len(days)):
        scores = {}
        for key,codes in peers.items():
            sample = [{c:prices[d][c] for c in codes if c in prices[d]} for d in days[i-4:i+1]]
            if all(len(row)>=10 for row in sample):
                scores[key] = compound([fmean(row.values()) for row in sample])
        if selected in scores:
            rank = 1+sum(r>scores[selected] for r in scores.values())
            result.append(dict(日=str(days[i]),名次=rank,可比组数=len(scores),前两成=rank<=len(scores)*0.2))
    return result


def rank_boards(rows):
    """在参评的申万三级行业内计算五项中秩分位，取前五。"""
    metrics = ("相对前20日倍数", "五日超额", "上涨占比", "日涨幅中位", "五日跑赢天数")
    for key in metrics:
        values = sorted(row[key] for row in rows)
        for row in rows:
            left = bisect_left(values, row[key])
            right = bisect_right(values, row[key])
            row.setdefault("分位", {})[key] = 50*(left+right)/len(values)
    for row in rows:
        row["情绪分"] = fmean(row["分位"].values())
    rows.sort(key=lambda r:(-r["情绪分"], -r["五日超额"], -r["有效数"], r["代码"]))
    return [dict(序号=i, **row) for i,row in enumerate(rows[:5], 1)]


def scan(data, day):
    """全市场扫描一次，只为前五批量读取 39 日明细（30 日诊断加 9 个历史截面）。"""
    days, totals, market = market_window(data, day)
    boards = industries()
    history = {d:{} for d in days[-21:]}
    for d,c,r,amount,volume in trading_rows(data, days[-21:]):
        history[d][c] = (r, amount, volume)
    rows, pools = [], {}
    benchmark = compound(market[-5:])
    for key,board in boards.items():
        codes = pools[key] = members(board)
        samples = [[quotes[c] for c in sorted(codes & quotes.keys())] for quotes in history.values()]
        if min(map(len, samples[-5:]))<10:
            continue
        shares = [percent(fsum(v for _,v,_ in sample),float(total.amount)) if sample else None
                  for sample,total in zip(samples,totals[-21:])]
        if not all(shares):
            continue
        changes = [fmean(r for r,_,_ in sample) for sample in samples[-5:]]
        today = [r for r,_,_ in samples[-1]]
        rows.append(dict(代码=key,名称=board["name"],分类="申万三级",名单日期=board["day"],
                         有效数=len(today),日涨幅=changes[-1],日涨幅中位=median(today),
                         上涨占比=percent(sum(r>0 for r in today),len(today)),
                         成交量占大盘=percent(sum(v for _,_,v in samples[-1]),totals[-1].volume),
                         成交占全市场=shares[-1],相对前20日倍数=shares[-1]/fmean(shares[:-1]),
                         五日超额=compound(changes)-benchmark,
                         五日跑赢天数=sum(x>y for x,y in zip(changes,market[-5:]))))
    stamps = [b["day"] for b in boards.values()]
    top = rank_boards(rows)
    if top:
        chosen = set().union(*(pools[r["代码"]] for r in top))
        quotes, names = read_stocks(data, days[-39:], chosen)
        for row in top:
            codes = pools[row["代码"]]
            history = [{c:q[c] for c in codes if c in q} for q in quotes]
            detail = analyse(row["代码"]+" "+row["名称"], row["名单日期"], codes,
                             days[-39:], totals[-39:], market[-39:], history, names, [])
            row["生命周期"] = detail["生命周期"]
            row["梯队"] = representatives(detail["个股"])
            row.update({k:detail[k] for k in ("涨停有效数","涨停数","炸板数","炸板率",
                       "晋级有效数","晋级率","首板数","连板数","板数待核","最高板","封板名单")})
            row["剔除最大成交股涨幅"] = detail["剔除最大成交股涨幅"]
            row["上涨家数"] = detail["上涨家数"]
    return dict(行情日=str(days[-1]),名单日期范围=[min(stamps),max(stamps)],
                口径="申万三级 · 最新名单回看历史" if max(stamps)>str(days[-1]) else "申万三级 · 沪深有效成交股",
                收录=len(boards),参评=len(rows),沪深等权日涨幅=market[-1],
                沪深等权五日涨幅=benchmark,沪深有效数=totals[-1].traded,沪深上涨数=totals[-1].rising,
                沪深成交量股=totals[-1].volume,前五=top,
                广泛上涨行业=sum(r["上涨占比"]>=60 and r["日涨幅中位"]>0 for r in rows),
                相对防御行业=sum(r["五日超额"]>0 and r["五日超额"]+benchmark<0 for r in rows))


def collect(data, a):
    if a.board is None:
        return scan(data, a.day)
    boards = industries()
    key = select_board(boards, a.board)
    board = boards[key]
    peers = {k: members(b) for k,b in boards.items()}
    days, totals, market = market_window(data, a.day)
    history, names = read_stocks(data, days, peers[key])
    ranks = peer_ranks(data, days, peers, key)
    return analyse(key+" "+board["name"], board["day"], peers[key], days, totals, market, history, names, ranks)


def analyse(title, stamp, codes, days, totals, market, history, names, ranks):
    """榜单和单行业复用同一组个股筛选规则。"""
    now = history[-1]
    if not now:
        raise ValueError("该行业在末日无可用成交")
    ret = [avg(float(b.change_pct) for b in row.values()) for row in history]
    shares = [percent(sum(float(b.amount_cny) for b in row.values()),float(total.amount)) if row else None
              for row,total in zip(history,totals)]
    prev = shares[-21:-1]
    multiple = shares[-1]/fmean(prev) if all(prev) else None
    top = sorted(now, key=lambda c:(-now[c].amount_cny,c))
    amount = sum(float(b.amount_cny) for b in now.values())
    records, ma, breakout = [], [], []
    sealed, broken, prior, eligible = set(), set(), set(), set()
    for c in top:
        b = now[c]
        # 仅采用截至当日连续有效的窗口，缺口前后的数据不拼接。
        seq = []
        for group in reversed(history[-30:]):
            if c not in group:
                break
            seq.append(group[c])
        seq.reverse()
        r = [float(x.change_pct) for x in seq]
        flags = []
        for j,x in enumerate(seq):
            if j<5 or x.st is not False or not x.preclose:
                flags.append(None)
                continue
            floor, cap = limits(x)
            flags.append(None if x.low<floor or x.high>cap else
                         "封" if x.close_raw==cap else "炸" if x.high==cap else "未触板")
        if flags[-1]:
            eligible.add(c)
            if flags[-1]=="封":
                sealed.add(c)
            if flags[-1]=="炸":
                broken.add(c)
        if len(flags)>=2 and flags[-2]=="封":
            prior.add(c)
        streak = 0
        for f in reversed(flags):
            if f!="封":
                break
            streak += 1
        # 用日涨跌幅还原相对价格路径，防止除权造成假突破。
        levels = [1.]
        for v in r:
            levels.append(levels[-1]*(1+v/100))
        hits = [seq[i-1].day for i in range(21,len(levels)) if levels[i]>max(levels[i-20:i])]
        above = levels[-1]>fmean(levels[-20:]) if len(r)>=20 else None
        if above is not None:
            ma.append(above)
        if len(r)>=21:
            breakout.append(b.day in hits)
        pairs = list(zip(r[-10:],ret[-min(len(r),10):]))
        down = [x-y for x,y in pairs if y<0]
        up = [x-y for x,y in pairs if y>0]
        item = dict(代码=c,名称=names.get(c),ST=b.st,日涨幅=r[-1],涨停状态=flags[-1],
                    连板=streak if flags[-1] else None,
                    板数为下限=bool(streak and (streak==len(flags) or flags[-streak-1] is None)),
                    成交亿元=float(b.amount_cny)/1e8,
                    板内成交占比=percent(float(b.amount_cny),amount),
                    前20日成交中位亿元=med(float(x.amount_cny)/1e8 for x in seq[-21:-1]) if len(r)>=21 else None,
                    站上MA20=above,近十日首次突破=str(hits[0]) if hits and len(r)>=30 else None,
                    连续样本日=len(r),MA20五日上行=fmean(levels[-20:])>fmean(levels[-25:-5]) if len(r)>=25 else None,
                    今日突破=b.day in hits if len(r)>=21 else None,
                    回撤20=drawdown(r[-20:]) if len(r)>=20 else None,
                    弱日数=len(down),弱日平均超额=avg(down),强日数=len(up),强日平均超额=avg(up),跟涨日数=sum(x>0 and y>0 for x,y in pairs))
        for n in (3,5,20):
            x = compound(r[-n:]) if len(r)>=n else None
            item[f"涨幅{n}"] = x
            item[f"板内超额{n}"] = excess(x,compound(ret[-n:]))
        records.append(item)
    # 同组只给候选线索，板块带动、流通盘、产业地位仍需研究者另行核实。
    if len(records)>=10:
        for row in records:
            row["复核线索"] = []
        def pick(key, reverse=True):
            valid_rows = [row for row in records if row[key] is not None and row["ST"] is False]
            if len(valid_rows)<10:
                return set()
            cutoff = sorted((row[key] for row in valid_rows),reverse=reverse)[len(valid_rows)//5-1]
            return {row["代码"] for row in valid_rows if (row[key]>=cutoff if reverse else row[key]<=cutoff)}
        fast, trend, weak = pick("板内超额5"), pick("板内超额20"), pick("板内超额5",False)
        liquid = pick("前20日成交中位亿元") & pick("板内成交占比")
        for row in records:
            code, hints = row["代码"], row["复核线索"]
            if code in fast and row["板内超额5"]>0 and (row["连板"] or row["近十日首次突破"]):
                hints.append("情绪领涨")
            if code in trend and row["板内超额20"]>0 and row["MA20五日上行"] and row["站上MA20"]:
                hints.append("趋势领涨")
            if code in liquid:
                hints.append("成交核心")
            if code in weak and row["板内超额5"]<0 and row["弱日数"]>=2 and row["弱日平均超额"]<0:
                hints.append("相对弱势")
            if (not hints and row["ST"] is False and row["跟涨日数"]>=2
                    and row["板内超额5"] is not None and row["板内超额5"]<0):
                hints.append("后排跟随")
    valid = prior & eligible
    out = dict(板块=title,名单日期=stamp,行情日=str(days[-1]),
               口径="最新固定名单回看历史，非历史时点成分" if stamp and stamp>str(days[-1]) else
                   "申万三级 · 固定沪深成分回看",
               沪深名单数=len(codes),有效数=len(now),
               成交量占大盘=percent(sum(b.volume for b in now.values()),totals[-1].volume),
               无有效行情=sorted(codes-set(now)),成交占全市场=shares[-1],相对前20日倍数=multiple,
               成交占比120日分位=percent(sum(x<shares[-1] for x in shares)+shares.count(shares[-1])/2,120)
                    if len(shares)==120 and None not in shares else None,
               前三成交占比=sum(x["板内成交占比"] for x in records[:3]),
               剔除最大成交股涨幅=avg(x["日涨幅"] for x in records[1:]),
               上涨家数=sum(x["日涨幅"]>0 for x in records),上涨占比=percent(sum(x["日涨幅"]>0 for x in records),len(now)),
               站上MA20=[sum(ma),len(ma)],突破前20日=[sum(breakout),len(breakout)],
               收益={},回撤20=drawdown(ret[-20:]) if None not in ret[-20:] else None,
               涨停有效数=len(eligible),涨停数=len(sealed),炸板数=len(broken),炸板率=percent(len(broken),len(sealed|broken)),
               昨板今日有成交=len(prior),晋级有效数=len(valid),晋级率=percent(len(valid & sealed),len(valid)),
               昨板隔夜中位=med(100*(float(now[c].open_raw/now[c].preclose)-1) for c in prior if now[c].preclose),
               昨板日内中位=med(100*(float(now[c].close_raw/now[c].open_raw)-1) for c in prior),
               近五日同类排名=ranks,个股=records,
               生命周期=lifecycle.assess(history, market, names, days))
    for n in (1,5,20):
        x,y = compound(ret[-n:]),compound(market[-n:])
        key = "日涨幅" if n==1 else f"涨幅{n}"
        out["收益"][n] = dict(板块=x,沪深等权=y,超额=excess(x,y),
                              成分中位=med(row[key] for row in records if row[key] is not None))
    out.update(limit_summary(records))
    return out


def limit_summary(records):
    """连续收盘封板才计连板。前一日缺乏有效判断时，不能把单日封板当作首板。"""
    sealed = [{k:r[k] for k in ("代码","名称","连板","板数为下限")}
              for r in records if r["涨停状态"]=="封"]
    sealed.sort(key=lambda r:(-r["连板"],r["代码"]))
    return dict(首板数=sum(r["连板"]==1 and not r["板数为下限"] for r in sealed),
                连板数=sum(r["连板"]>=2 for r in sealed),
                板数待核=sum(r["连板"]==1 and r["板数为下限"] for r in sealed),
                最高板=sealed[0]["连板"] if sealed else None,封板名单=sealed)


def representatives(records):
    """每个角色最多展示一只，兼任时保留各自证据，缺少可靠样本时不强行补位。"""
    selected = {}
    for hint, metric, sign in (("情绪领涨","板内超额5",1), ("趋势领涨","板内超额20",1),
                               ("成交核心","板内成交占比",1), ("后排跟随","板内超额5",1),
                               ("相对弱势","板内超额5",-1)):
        candidates = [r for r in records if hint in r.get("复核线索",[])]
        if candidates:
            selected[hint] = max(candidates, key=lambda r:sign*r[metric])
    return selected


class SectorReport(Report):
    """只改变本报告的表格。每格第一行为主值，其余为解释，手机按板块折成卡片。"""
    style = Report.style + (Path(__file__).with_name("sector.css")).read_text(encoding="utf-8")

    def table(self, heading, headers, rows, note="", kind=""):
        columns = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
        body = []
        for row in rows:
            cells = []
            for label, value in zip(headers, row, strict=True):
                lines = str(value if value is not None else "—").splitlines()
                content = "".join(f"<span>{escape(x)}</span>" for x in lines)
                cells.append(f'<td data-label="{escape(label)}">{content}</td>')
            body.append("<tr>"+"".join(cells)+"</tr>")
        if not body:
            body.append(f'<tr><td colspan="{len(headers)}">本期没有满足样本要求的行业。</td></tr>')
        self.parts.append(f'<section class="{kind}"><h2>{escape(heading)}</h2>'
                          f'<table aria-label="{escape(heading)}"><thead><tr>{columns}</tr></thead>'
                          f'<tbody>{"".join(body)}</tbody></table>'
                          + (f"<p>{escape(note)}</p>" if note else "") + "</section>")


def signed(value, unit="%"):
    return "—" if value is None else f"{value:+.2f}{unit}"


def signal(row, market):
    if row["上涨占比"]>=60 and row["日涨幅中位"]>0:
        return "多数上涨"
    if row["日涨幅"]>0 and row["日涨幅中位"]<0:
        return "少数股拉动"
    if row["上涨占比"]<40 and row["相对前20日倍数"]>1 and row["日涨幅中位"]<0:
        return "份额升、涨少"
    return "相对抗跌" if market<row["日涨幅"]<0 else "走势分化"


def height(row):
    if not row["涨停有效数"]:
        return "无可比样本"
    if not row["涨停数"]:
        return "无封板"
    if row["板数待核"] and not row["连板数"]:
        return "板数待核"
    prefix = "至少" if any(r["板数为下限"] for r in row["封板名单"]) else ""
    return f"最高{prefix} {row['最高板']} 板"


def relay(row, full=False):
    """列出实际分子和分母。无晋级样本和有样本但全部断板分开表述。"""
    if not row["涨停有效数"]:
        return "无有效限价样本"
    lines = []
    for r in row["封板名单"]:
        if not full and r["连板"]<2:
            continue
        level = "板数待核" if r["板数为下限"] and r["连板"]==1 else (
            ("至少 " if r["板数为下限"] else "")+str(r["连板"])+" 板")
        lines.append(f"{r['名称'] or ''} {r['代码'][-6:]} · {level}")
    if not lines and not row["板数待核"]:
        lines.append("仅有首板" if row["首板数"] else "无封板")
    if row["板数待核"] and not full:
        lines.append(f"{row['板数待核']} 家板数待核")
    n, won = row["晋级有效数"], row["连板数"]
    if n:
        lines.append(f"昨板晋级 {won}/{n} · {fmt(row['晋级率'],'%',1)}" if won else f"可比昨板 {n} 家全部断板")
    else:
        lines.append("昨板无可比样本")
    if row["炸板数"]:
        lines.append(f"炸板 {row['炸板数']} 家 · {fmt(row['炸板率'],'%',1)}")
    if 0<n<3:
        lines.append("晋级样本少于 3 家")
    if won and not row["首板数"] and not row["板数待核"]:
        lines.append("连板延续，暂无新增首板")
    elif not won and row["首板数"] and n:
        lines.append("有新首板，昨日封板股未延续")
    return "\n".join(lines)


def roles(row, *keys):
    notes = []
    for key in keys:
        r = row["梯队"].get(key)
        if not r:
            continue
        if key=="成交核心":
            evidence = "板内成交额占 "+fmt(r["板内成交占比"],"%",1)
            if r.get("弱日数",0)>=2:
                evidence += f" · {r['弱日数']} 个行业下跌日平均超额 "+signed(r["弱日平均超额"]," 个百分点")
        else:
            n = 20 if key=="趋势领涨" else 5
            evidence = f"{n} 日超额 "+signed(r[f"板内超额{n}"]," 个百分点")
            if key=="趋势领涨":
                evidence += " · 20 日最大回撤 "+fmt(r.get("回撤20"),"%")
        notes.extend([f"{key} · {r['名称'] or r['代码'][-6:]}",
                      f"{r['代码'][-6:]}　{signed(r['日涨幅'])}", evidence])
    return "\n".join(notes) if notes else "暂无候选"


def ranking_rows(top, market):
    for r in top:
        count = f"{r['涨停数']} 家 · {height(r)}" if r["涨停数"] else height(r)
        breakdown = f"首板 {r['首板数']} / 连板 {r['连板数']}" if r["涨停数"] else ""
        if r["涨停有效数"]:
            breakdown += f"\n可估算 {r['涨停有效数']} 家"
        yield (f"{r['序号']:02}　{r['名称']}\n{r['代码']} · 申万三级",
               fmt(r["情绪分"],digits=1)+"\n"+signal(r,market)+"\n"+r.get("生命周期",{}).get("阶段",""),
               signed(r["日涨幅"])+f"\n上涨 {fmt(r['上涨占比'],'%',1)}\n{r['上涨家数']} / {r['有效数']} 家",
               signed(r["五日超额"],"") + f"\n跑赢 {r['五日跑赢天数']} / 5 日",
               fmt(r["成交量占大盘"],"%",4),
               fmt(r["相对前20日倍数"]," 倍")+f"\n占大盘 {fmt(r['成交占全市场'],'%',3)}",
               count+"\n"+breakdown.strip())


def ladder_table(doc, rows):
    doc.table("标的梯队", ["板块","领涨候选","中军候选","后排与弱势","连板与晋级"],
              [(r["名称"]+"\n"+r["代码"],roles(r,"趋势领涨","情绪领涨"),roles(r,"成交核心"),
                roles(r,"后排跟随","相对弱势"),relay(r)) for r in rows],
              "每个角色最多列一只，允许兼任。代码旁为当日涨跌，超额相对所属行业等权收益。"
              "中军仅按成交额筛选，无法从日线判断盘中带动顺序。末列列出全部连板股。","ladder")


def assessment(data):
    rows = data["前五"]
    names = [r["名称"] for r in rows if r["上涨占比"]>=60 and r["日涨幅中位"]>0]
    broad = "、".join(names)+"的上涨占比达到六成且涨幅中位数为正。" if names else "没有行业同时达到六成上涨且涨幅中位数为正。"
    lead = rows[0]
    up = sum(r["日涨幅"]>0 for r in rows)
    total = sum(r["涨停数"] for r in rows)
    chains = sum(r["连板数"] for r in rows)
    eligible = sum(r["晋级有效数"] for r in rows)
    broken = sum(r["炸板数"] for r in rows)
    context = (f"参评的 {data['参评']} 个行业中，{data['广泛上涨行业']} 个当日至少六成上涨且中位数为正，"
               f"{data['相对防御行业']} 个近五日下跌但跑赢市场。两项观察窗口不同，可能重叠。"
               if "广泛上涨行业" in data else "")
    return (context + f"沪深 {data['沪深有效数']:,} 只有效成交股中，{data['沪深上涨数']:,} 只上涨"
            f"（{fmt(percent(data['沪深上涨数'],data['沪深有效数']),'%')}）。"
            f"入榜的 {len(rows)} 个行业中，{up} 个当日收涨。{broad}"
            f"排名第一的{lead['名称']}近 5 日跑赢沪深等权基准 {lead['五日跑赢天数']} 天，"
            f"当日成分涨幅中位数为 {signed(lead['日涨幅中位'])}，"
            f"剔除成交额最大的一只股票后，行业等权涨跌幅为 {signed(lead['剔除最大成交股涨幅'])}。",
            f"入榜行业合计 {total} 家封板，其中 {sum(r['首板数'] for r in rows)} 家首板、{chains} 家连板"
            + (f"、{sum(r['板数待核'] for r in rows)} 家板数待核" if any(r["板数待核"] for r in rows) else "")
            + f"，另有 {broken} 家触板后未封住。"
            + (f"昨日封板且今日可比的 {eligible} 家中，{chains} 家晋级。" if eligible else "昨日封板股缺少可比样本，晋级率留空。")
            + ("晋级样本较少，暂不据此判断接力普遍转强。" if 0<eligible<3 else "")
            + "封板仅补充说明尾部表现。后续重点核对行业参与面、成交集中度和经营数据能否共同改善。")


LIMIT_NOTE = ("封板按收盘达到估算涨停价统计，连续两个及以上交易日封板计连板。"
              "晋级率以昨日封板且今日可比的股票为分母，炸板率以今日触板股为分母。"
              "ST、连续样本不足六日及异常限价样本不参与封板统计。日线无法还原盘中开板次数。")


def ladder_rows(data):
    """检索范围和报告共用梯队，避免研究未上榜的公司。"""
    if "前五" in data:
        return data["前五"]
    code, name = data["板块"].split(" ", 1)
    return [dict(data, 名称=name, 代码=code, 梯队=representatives(data["个股"]))]


def save_html(data, *, research=None):
    day = data["行情日"]
    folder = Path("sector") / day
    rows = ladder_rows(data)
    # 重复渲染同一批数据时不沿用上次研究，避免 JSON 与 HTML 不一致。
    data.pop("看涨逻辑", None)
    logic = []
    if research is not None:
        logic, warnings = evidence.select(day, rows, research)
        for warning in warnings:
            print(warning, file=sys.stderr)
        if logic:
            data["看涨逻辑"] = logic
    if "前五" in data:
        top = data["前五"]
        dates = " 至 ".join(dict.fromkeys(data["名单日期范围"]))
        doc = SectorReport("板块情绪",day+"　/　"+data["口径"],
                           f"收录 {data['收录']} 个行业，{data['参评']} 个参评。沪深等权当日 {signed(data['沪深等权日涨幅'])}，"
                           f"近 5 日 {signed(data['沪深等权五日涨幅'])}。"
                           + (f"名单日期 {dates} 晚于行情日，历史比较存在成分偏差风险。" if max(data["名单日期范围"])>day else ""))
        doc.table("候选板块",["行业与代码","情绪分","当日涨跌","5 日超额（百分点）","成交量占大盘","成交额占比倍数","封板与高度"],
                  ranking_rows(top,data["沪深等权日涨幅"]),
                  "上涨家数 / 有效家数按当日统计。成交量占大盘按成交股数计算，成交额占比倍数为当日成交额份额除以前 20 日均值。","rank")
        if top:
            ladder_table(doc,top)
            lifecycle.render(doc, rows)
            evidence.render(doc, rows, logic)
            doc.section("收盘观察",*assessment(data))
        doc.section("样本与评分",
                    f"行情来自本地沪深日线，申万三级名单日期为 {dates}。近 5 日每天至少 10 只有效股，且成交额占比连续 21 日有效。"
                    "固定名单回看历史可能包含事后成分。",
                    "成交量占大盘等于板块成交股数除以同日沪深有效股票成交股数，排除北交所。成交量占比和封板数据仅供观察。"
                    "成交额占比倍数、5 日等权超额、上涨占比、日涨幅中位数和 5 日跑赢天数各占情绪分的 20%。",
                    LIMIT_NOTE)
        return doc.save(folder,"板块情绪")

    d = data
    doc = SectorReport("板块情绪",day+"　/　申万三级　/　"+d["板块"],
                       f"名单日期 {d['名单日期']}，{d['有效数']} / {d['沪深名单数']} 家有效。"
                       f"上涨占比 {fmt(d['上涨占比'],'%')}，成交量占大盘 {fmt(d['成交量占大盘'],'%',4)}。"+d["口径"])
    doc.table("板块与市场",["交易日窗口","板块涨跌","沪深等权","超额（百分点）","成分中位数"],
              [(n, signed(r["板块"]),signed(r["沪深等权"]),signed(r["超额"],""),signed(r["成分中位"]))
               for n,r in d["收益"].items()])
    ladder_table(doc, rows)
    lifecycle.render(doc, rows)
    evidence.render(doc, rows, logic)
    doc.section("封板与连板",
                (f"可估算 {d['涨停有效数']} 家，封板 {d['涨停数']} 家，其中首板 {d['首板数']} 家、"
                 f"连板 {d['连板数']} 家、板数待核 {d['板数待核']} 家。{height(d)}。" if d["涨停有效数"] else ""),
                "。".join(relay(d,full=True).splitlines())+"。", LIMIT_NOTE)
    doc.section("参与面与赚钱效应",
                f"成交额占大盘 {fmt(d['成交占全市场'],'%',4)}，为前 20 日均值的 {fmt(d['相对前20日倍数'])} 倍。"
                f"前三成交额占板块 {fmt(d['前三成交占比'],'%')}。剔除最大成交股后涨跌 {signed(d['剔除最大成交股涨幅'])}。",
                "，".join(f"{k} 为 {d[k][0]} / {d[k][1]} 家" for k in ("站上MA20","突破前20日"))+"。",
                f"昨日封板股今日隔夜收益中位数 {signed(d['昨板隔夜中位'])}，日内收益中位数 {signed(d['昨板日内中位'])}。")
    if d["近五日同类排名"]:
        doc.table("同类板块五日超额排名",["交易日","名次","可比板块数"],
                  [(x["日"],x["名次"],x["可比组数"]) for x in d["近五日同类排名"]])
    doc.table("个股复核线索",["名称与代码","初筛线索","日涨幅","5 日涨幅","20 日涨幅","成交额（亿元）","连续封板"],
              [(f"{r['名称'] or '暂无简称'}\n{r['代码'][-6:]}","、".join(r.get("复核线索",[])) or "待核",
                signed(r["日涨幅"]),signed(r["涨幅5"]),signed(r["涨幅20"]),fmt(r["成交亿元"]),
                ("至少 " if r["板数为下限"] else "")+str(r["连板"])+" 板" if r["连板"] is not None else "—")
               for r in d["个股"]],
              "来源为本地沪深日线。候选线索还需结合催化、分歧与修复表现验证。"
              + ("无有效行情的代码包括 "+"、".join(d["无有效行情"])+"。" if d["无有效行情"] else ""))
    return doc.save(folder,"板块情绪_"+d["板块"])




def compact(value):
    if isinstance(value, dict):
        return {k:compact(v) for k,v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return round(value,5) if isinstance(value,float) else value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board", help="申万三级行业名称或代码")
    p.add_argument("--day", type=date.fromisoformat)
    p.add_argument("--offline", action="store_true", help="仅使用已有行情")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="输出固定来源与本次待查对象，不生成中间报告")
    mode.add_argument("--evidence", type=Path, help="合并经原文核实的看涨逻辑 JSON")
    args = p.parse_args()
    try:
        with market_session(args.day, offline=args.offline) as data:
            result = collect(data, args)
        if args.plan:
            result = evidence.plan(result["行情日"], ladder_rows(result))
        else:
            research = json.loads(args.evidence.read_text(encoding="utf-8-sig")) if args.evidence else None
            print(save_html(result, research=research), file=sys.stderr)
        print(json.dumps(compact(result),ensure_ascii=False,allow_nan=False,indent=2))
    except (ValueError, OSError, RuntimeError) as exc:
        p.error(str(exc))
