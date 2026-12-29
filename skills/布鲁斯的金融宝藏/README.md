# 布鲁斯的金融宝藏 · 大盘复盘

给定一个截至日期，生成一份沪深 A 股盘后 HTML 报告。报告先说明指数、上涨家数和成交金额是否相互印证，再从市场环境、中期结构和短期波动三个层次解释分歧，列出资金流向、证据缺口和下次复核条件。

分析规则见 [SKILL.md](SKILL.md)。视频时间索引、原始观点和复算示例见[材料与归因](references/材料与归因.md)。

## 如何运行

在项目根目录 `投资分析/` 打开 PowerShell。使用 Python 3.10 或更高版本。首次联网运行前执行 `python -m pip install -r requirements.txt`。

```powershell
# 按北京时间查询最近交易日，优先复用同日快照
python -B -m skills.布鲁斯的金融宝藏.scripts

# 指定截至日，非交易日由市场日报确定最近交易日
python -B -m skills.布鲁斯的金融宝藏.scripts --date 2026-12-13

# 离线复算时，必须填写已缓存的实际交易日
python -B -m skills.布鲁斯的金融宝藏.scripts --date 2026-12-11 --offline
```

命令成功后打印 HTML 的绝对路径。需要重新抓取时加 `--refresh`，它与 `--offline` 互斥。下文用 `D` 表示市场日报返回的实际交易日，各项数据均以这个日期为准。

## 调用了哪些脚本

只需运行[专用入口](scripts/__main__.py)。入口直接导入 [src 的 Python 接口](../../src/README.md)，通过返回对象传递数据。通用模块负责取数和基础指标，`scripts/` 负责三层判断与报告生成，`references/` 保存依据和补录记录，`assets/` 保存页面样式。

| 脚本或模块 | 读取什么 | 完成什么工作 |
|---|---|---|
| [market_report.generate](../../src/reports/market_report.py) | 截至日、`with_turnover=True` 和缓存选项 | 返回实际交易日、市场与行业指标、逐股明细、指数收盘序列和近六日广度 |
| [fund_flow.generate](../../src/reports/fund_flow.py) | 上一步返回的 `report.day` 和缓存选项 | 返回截至 D 的 1、5、20 个交易日分类净额，同时写入 `fund_flow.json` |
| [analysis.py](scripts/analysis.py) | `MarketReport`、分单结果及按日补录的资料 | 比较六日广度和成交分布，调用 [report_breadth](../../src/features/breadth.py) 复核行业集中度，校验中期判据有效期并统计方向 |
| [sources.py](scripts/sources.py) | 交易日序列、外部数据或本地缓存 | 补充估值、中美国债收益率、股指期货、恒生指数、ETF 份额及期权成交和持仓数据 |
| [layers.py](scripts/layers.py) | 行情、扩展数据和已核验的资料 | 解释长期环境，列出六项中期结构指标的读数、依据和局限 |
| [render.py](scripts/render.py) 与 [style.css](assets/style.css) | 分析结果、来源、缺失项和样式 | 组合三层分析、资金表和复核条件，内嵌图表和样式，由入口写出 HTML |

## 如何阅读报告

- **市场结论**放在第一章。[market_summary](scripts/analysis.py) 比较相邻交易日的上涨范围，结合指数、成交分布及当日分单解释盘面，说明中期判断的把握程度，最后给出下一交易日的观察重点。缺少分单时只说明缺口。
- **市场环境**按月或季度观察估值、利率和汇率。对照估值历史分位与利率方向，说明哪些因素相互支持，哪些仍有分歧。
- **中期结构**观察估值位置、股债利差、稳定资金持仓、IF 年化基差、宽基 ETF 份额和恒指。至少四项有有效判据才综合判断，至少四项同向才记为方向一致。缺少判据时保留读数并标为待定。
- **短期波动**对照指数表现、成分股与全市场上涨比例、上涨组成交额占比、两种 TRIN、成交额量比和期权认沽认购比（PCR）。若成交集中在少数行业，再检查剔除这些行业后分歧是否仍然存在。
- **资金流向**单独展示不同订单规模的净额，单位为亿元。三个累计窗口相互重叠，不能相加。涨跌组的成交金额只能描述成交分布，不能用于推断账户身份。

## 输入、产物与缺失处理

| 路径 | 用途 |
|---|---|
| `workspace/market/reports/D/` | 通用接口同时保存 `metrics.json`、`stocks.csv`、`fund_flow.json` 和日报，供人工复核 |
| `workspace/cache/market/data/` | 按交易日保存市场日线、指数历史与资金快照，离线复算需要保留对应日期的缓存 |
| `workspace/skill_bulusi/data/D/` | 按来源保存复盘专用的扩展数据 |
| `skills/布鲁斯的金融宝藏/references/D.json` | 补录经核验的政策、资金利率、离岸汇率、股东披露和期货到期日等，见[按日记录示例](references/2026-12-11.json) |
| `workspace/skill_bulusi/reports/D/大盘环境.html` | 最终报告。同日重跑会覆盖该文件。页面可离线打开，查看原始资料的链接需保留项目目录结构 |

命令行只读取已经补录的资料。新增日期时，按 [SKILL.md](SKILL.md) 核对来源、数据日和可得日，再写入对应日期的 JSON。没有核实的项目保留缺口，不能沿用其他日期的值。市场主数据校验失败时停止生成。可选的分单或扩展数据缺失时，报告会注明缺口。

修改专用脚本后，在项目根目录执行 `python -B -m unittest skills.布鲁斯的金融宝藏.scripts.test_skill` 运行[回归测试](scripts/test_skill.py)，再用缓存离线复算并核对报告中的日期与来源。
