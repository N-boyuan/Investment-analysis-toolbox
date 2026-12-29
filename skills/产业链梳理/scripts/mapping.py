"""从网站专题生成 HTML 标的清单。终端保留 Markdown，可用 --save 同时保存 Markdown。"""

import argparse
from datetime import date, datetime
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.storage import CN
from src.reports.html_report import Report
SOURCE = re.compile(r"https://static\.cninfo\.com\.cn/finalpage/(\d{4}-\d\d-\d\d)/\d+\.PDF#page=([1-9]\d*)")


def read_topics(site):
    """按页面加载次序发现专题，仅解析严格 JSON，不执行 JavaScript。"""
    index = (site / "index.html").read_text(encoding="utf-8")
    topics = {}
    for filename in re.findall(r'<script\b[^>]*\bsrc=["\'](?:\./)?(industry-[\w-]+\.js)(?:\?[^"\']*)?["\']', index):
        data = (site / filename).read_text(encoding="utf-8")
        prefix, _, value = data.partition("=")
        key = prefix.strip().removeprefix("industryTopics.")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in topics:
            raise ValueError(f"{filename} 专题标识非法或重复")
        topics[key] = json.loads(value.strip().removesuffix(";"))
    if not topics:
        raise ValueError("未在网站入口找到专题脚本")
    # 网站只维护六位代码。旧版独立专题仍可使用自身携带的简称。
    market = site / "market.js"
    if market.exists():
        raw = market.read_text(encoding="utf-8").partition("=")[2].strip().removesuffix(";")
        names = {symbol[-6:]: name for symbol, name in json.loads(raw)["names"].items()}
        for topic in topics.values():
            for node in topic["nodes"]:
                for firm in node["firms"]:
                    code = firm["code"]
                    firm["name"] = names.get(code) or firm.get("name") or code
    return topics


def aggregate(topics):
    """公司以六位代码为键。每条映射独立保留原始证据，不按公司合并业务事实。"""
    companies = {}
    coverage = []
    for topic, data in topics.items():
        ids = set()
        for node in data["nodes"]:
            if node["id"] in ids:
                raise ValueError(f"{topic} 环节标识重复 {node['id']}")
            ids.add(node["id"])
            label = data["title"] + " / " + node["name"]
            seen = set()
            for firm in node["firms"]:
                code = firm["code"]
                if not isinstance(code, str) or not re.fullmatch("[0-9]{6}", code) or code in seen:
                    raise ValueError(f"{label} 代码非法或同一环节重复 {code}")
                seen.add(code)
                if not all(firm[field].strip() for field in ("name", "tag", "fact", "limit")) or not firm["sources"]:
                    raise ValueError(f"{label} {code} 缺少事实、边界或来源")
                company = companies.setdefault(code, {"name": firm["name"], "roles": []})
                if company["name"] != firm["name"]:
                    raise ValueError(f"{code} 同一代码对应多个名称，请核对更名和主体")
                links = []
                for title, url in firm["sources"]:
                    match = SOURCE.fullmatch(url)
                    if not title or not match:
                        raise ValueError(f"{code} 请核对披露标题、链接及页码")
                    day, page = match.groups()
                    date.fromisoformat(day)
                    links.append((f"{title} p.{page} · {day}", url))
                company["roles"].append((label, firm, links))
            coverage.append((label, len(seen)))
    return companies, coverage


def selected_companies(topics, code):
    companies, coverage = aggregate(topics)
    if code is not None:
        if code not in companies:
            raise ValueError(f"{code} 未在所选专题收录，不能据此排除相关业务")
        companies = {code: companies[code]}
    return companies, coverage


def report(topics, code=None):
    companies, coverage = selected_companies(topics, code)
    count = sum(len(c["roles"]) for c in companies.values())
    lines = ["# 产业链地图 · 标的汇总", "",
             f"{len(companies)} 家样本公司，{count} 条环节映射。按证券代码去重，披露时间见各条链接。",
             "同一公司可能跨环节，分项收入可能重叠。收录代表有相关披露，不代表已量产或存在特定客户关系。", ""]
    if not code:
        thin = [f"{label}（{n} 家）" for label, n in coverage if n < 2]
        lines += [f"检查了 {len(coverage)} 个环节。仅列零至一家样本的环节包括 " + "、".join(thin)
                  if thin else f"检查了 {len(coverage)} 个环节，均有多家公司样本。", ""]
    lines += ["| 公司 | 代码 | 关联环节及披露进度 |", "|---|---|---|"]
    for k, company in companies.items():
        roles = "、".join(f"{label}（{f['tag']}）" for label, f, _ in company["roles"])
        lines.append(f"| {company['name']} | {k} | {roles} |")
    for k, company in companies.items():
        lines += ["", f"## {company['name']} {k}"]
        for label, firm, links in company["roles"]:
            lines += ["", f"### {label} · {firm['tag']}", "", firm["fact"], "",
                      "**还需核实**　" + firm["limit"], "", "　".join(f"[{t}]({u})" for t,u in links)]
    return "\n".join(lines) + "\n"


def save_html(topics, topic, code):
    companies, coverage = selected_companies(topics, code)
    day = datetime.now(CN).date().isoformat()
    count = sum(len(c["roles"]) for c in companies.values())
    doc = Report("产业链地图 · 标的汇总", " / ".join(t["title"] for t in topics.values()),
                 f"按证券代码去重后共 {len(companies)} 家公司、{count} 条环节映射。"
                 "来自本地专题，披露日见原文链接。收录不代表已量产或与特定客户有供货关系。")
    if not code:
        doc.table("环节覆盖", ["产业链 / 环节", "样本公司数"], coverage,
                  "优先复核只有一家或尚无样本的环节。同一公司的不同业务可能存在收入重叠。")
    doc.table("上市公司与业务进度", ["公司", "代码", "关联环节与进度"],
              [(c["name"], k, "、".join(f"{label}（{f['tag']}）" for label,f,_ in c["roles"]))
               for k,c in companies.items()])
    for k,c in companies.items():
        for label,firm,links in c["roles"]:
            doc.section(f"{c['name']} {k} · {label}", firm["tag"], firm["fact"],
                        "还需核实　"+firm["limit"], links=links)
    return doc.save(Path("industry") / (topic or "all") / day, "标的汇总_"+(code or "all"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    topics = read_topics(ROOT / "website")
    parser.add_argument("--topic", choices=topics, help="默认检查所有专题")
    parser.add_argument("--code", help="仅显示该股票的所有映射，保留前导零")
    parser.add_argument("--save", action="store_true", help="写入 workspace/industry，覆盖同名汇总")
    args = parser.parse_args()
    selected = {args.topic: topics[args.topic]} if args.topic else topics
    try:
        result = report(selected, args.code)
        print(save_html(selected, args.topic, args.code), file=sys.stderr)
    except ValueError as error:
        parser.error(str(error))
    if args.save:
        dest = ROOT / "workspace" / "industry" / f"mapping-{args.topic or 'all'}-{args.code or 'all'}.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(result, encoding="utf-8")
        print(dest)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
