"""可离线阅读的研究报告。只负责排版、文本转义与归档，分析内容由调用方提供。"""
from datetime import datetime
from html import escape
from pathlib import Path
import re

from src.data.storage import CN, WORKSPACE, atomic


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6fa;color:#162940;font:15px/1.75 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1180px,95%);margin:32px auto}
header,section{border-radius:16px;padding:22px 28px;margin:16px 0;background:white;border:1px solid #dde6ef}
header{background:#132e49;color:#fff;border:0;border-top:5px solid #44c7b0}
header small{color:#a7e3dc;font-weight:600}
h1,h2,p{margin:0}h1{font-size:clamp(23px,4vw,35px)}h2{font-size:19px;color:#135d62}
p{margin-top:9px;overflow-wrap:anywhere}a{color:#1663a4}
.scroll{overflow:auto;margin-top:14px;max-height:68vh}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e4eaf1;text-align:right;padding:10px 12px;white-space:nowrap}
th{background:#edf4f6;position:sticky;top:0;color:#36566c}
th:first-child,td:first-child{text-align:left}tr:hover{background:#f4fbf9}
footer{color:#51697b;font-size:13px} @media(max-width:650px){main{margin:10px auto}header,section{padding:16px}}
@media print{body{background:white}main{width:100%}.scroll{max-height:none;overflow:visible}
header,header small{background:white;color:#132e49}th,td{white-space:normal;padding:3px;font-size:10px}tr{break-inside:avoid}}
"""


def fmt(value, suffix="", digits=2):
    return "—" if value is None else f"{value:,.{digits}f}{suffix}"


class Report:
    # 子类可以追加局部排版规则，其他报告仍使用默认样式。
    style = STYLE

    def __init__(self, title, subtitle, summary):
        self.title = title
        self.parts = [f"<header><small>{escape(subtitle)}</small><h1>{escape(title)}</h1>"
                      f"<p>{escape(summary)}</p></header>", "<!-- 研究分析 -->"]

    def section(self, heading, *paragraphs, links=()):
        self.parts.append(f"<section><h2>{escape(heading)}</h2>")
        self.parts.extend(f"<p>{escape(p)}</p>" for p in paragraphs if p)
        self.sources(links)
        self.parts.append("</section>")

    def table(self, heading, headers, rows, note=""):
        columns = "".join(f"<th>{escape(s)}</th>" for s in headers)
        body = []
        for row in rows:
            cells = "".join(f"<td>{escape(str(x)) if x is not None else '—'}</td>" for x in row)
            body.append(f"<tr>{cells}</tr>")
        if not body:
            body.append(f'<tr><td colspan="{len(headers)}">暂无可用样本</td></tr>')
        self.parts.append(f'<section><h2>{escape(heading)}</h2><div class="scroll"><table>'
                          f'<thead><tr>{columns}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
                          + (f"<p>{escape(note)}</p>" if note else "") + "</section>")

    def sources(self, links):
        anchors = [f'<a href="{escape(url)}">{escape(title)}</a>' for title,url in links
                   if url.startswith("https://")]
        if anchors:
            self.parts.append('<p>'+"　".join(anchors)+'</p>')

    def save(self, folder: Path, name: str):
        # 同日重跑保留此前已补充过人工分析的版本。
        now = datetime.now(CN)
        stem = re.sub(r'[^\w.-]+', '_', name)[:85]
        path = WORKSPACE / folder / f"{stem}_{now:%H%M%S_%f}.html"
        html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<title>{escape(self.title)}</title><style>{self.style}</style></head><body><main>'
                + "\n".join(self.parts)
                + f'<footer>生成于北京时间 {now:%Y-%m-%d %H:%M} · 缺失值用 — 表示 · 仅供研究</footer>'
                '</main></body></html>')
        atomic(path, html.encode("utf-8"))
        return path
