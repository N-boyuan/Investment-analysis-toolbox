# A 股研究工具 · 使用与开发指南

在项目根目录用 Python 3.10 及以上版本运行。[../scripts/](../scripts/) 只保留三个命令入口。共享报表接口位于 [reports/](reports/)，其他 Python 程序可直接调用。

| 用途 | 命令入口 | 终端输出 |
|---|---|---|
| 回测示例 | [example.py](../scripts/example.py) | 同一段合成行情下，两种策略的每日信号、成交、持仓、权益和区间盈亏 |
| 策略回测和选股 | [python -m src.backtests](backtests/__main__.py) | 用同一份策略检查沪深全市场、查询个股信号、导出逐笔交易并统计胜率、平均盈利率与亏损率、盈亏比和单笔收益期望 |
| 大盘与板块 | [market.py](../scripts/market.py) | 六个指数、行业排名、涨跌分布、两版 TRIN、成交额、估值和 1、5、20 日分单净额 |
| 个股估值 | [stock.py](../scripts/stock.py) | 报价、PE、PB、ROE、未来三年归母净利润与每股收益预测、两种复合增长率及 PEG |

## 1　怎么运行

在 **投资分析根目录** 打开 PowerShell，即可以看见 `src`、`workspace`、`tests` 的目录。真实行情回测与筛选依赖 DuckDB，联网采集依赖 BaoStock。参见[数据源与缓存](data/README.md)。资金接口意外断连时，如系统有 `curl`，脚本会用它重试一次。

```powershell
python -m pip install -r requirements.txt
python -m scripts.example
python -m scripts.market
python -m scripts.stock --stock 600519 sz.300750

# 选择截至日期。首次联网后可在同一命令末尾追加 --offline 复算
python -m scripts.market --date 2026-12-14
python -m scripts.stock --date 2026-12-14 --stock sh.600519

# 位置参数只复算本地市场广度，输出 JSON
python -m scripts.market 2026-12-14
python -m scripts.market 2026-12-14 --source baostock-cache --save
python -m unittest discover -s tests -v
```

- 大盘默认按北京时间 15 时前取前一日、15 时后取当天作为截至日。联网时 BaoStock 按交易日历向前找最近交易日。若当日尚未发布数据，请稍后重试。资金数据缺失时单独提示，保留市场行情。快速查询的 `--save` 另存 `workspace/runs/<随机编号>/market.json`。
- 个股支持多只沪深 A 股。默认向腾讯行情查询最新报价，显示报价时间、滚动、静态和动态 PE。指定 `--date` 时采集 BaoStock 不复权收盘价、滚动 PE 和 PB。离线优先使用指定交易日的收盘快照，没有该文件时读取当天保存的腾讯报价并显示其时间。
- 两个采集入口的 `--refresh` 强制重取数据，`--offline` 只读实际交易日缓存。主行情缺失会报错。财报或研报缺失会单独告警，受影响的指标显示为 —。报告和缓存保存在 workspace，同日重算更新对应文件。

### 个股指标口径

[东方财富接口](data/eastmoney.py) 按公告日和研报发布日期筛选数据。[估值函数](features/financial.py) 以最近已披露的年报为基期，取接口可见的近 180 天研报，每家机构只用最新一份，逐年对非空值进行算术平均，分别列出归母净利润和 EPS 的样本数。接口仅返回部分近期明细，历史查询可能缺少研报且财报可能被重述，**不宜将这些预测作为历史回测信号**。

| 输出 | 计算方法与单位 |
|---|---|
| 归母净利润、EPS | 利润原值为元，展示为亿元。每股收益单位为元。基期归母净利润优先取年报，基期 EPS 优先取研报实际列，缺失时取年报基本 EPS。股本变化可能导致两种 EPS 存在差异 |
| 实际与估算 ROE | 实际值为最新披露报告期的累计加权 ROE。首年估算值为首年预测 EPS 除以最近每股净资产，未模拟未来净资产变化 |
| 三年预测复合增长率 | 分别对归母净利润和 EPS 计算 `((第三年预测值 / 基期值) ** (1/3) - 1) × 100%`。起点或终点非正时留空 |
| 首年预测 PE、PEG-TTM | 当前报价除以首年正预测 EPS。PEG-TTM 为滚动 PE 除以 EPS 三年复合增长率的百分数值，例如 20 倍除以 10 得 2。PE 或增速非正时不计算 PEG |

### 数据与产物

| 接口 | 原始数据 | 产物 |
|---|---|---|
| market_report | workspace/cache/market/data/交易日 | workspace/market/reports/交易日 下的 日报.md、metrics.json、stocks.csv、sectors.csv |
| fund_flow | 同日的 eastmoney_flow.json.gz | 与市场日报同目录的 fund_flow.json |
| stock | workspace/fundamentals/data/交易日，按来源和股票区分报价、财报和预测 | 终端打印各股指标 |
| [fundamentals.analyze](reports/fundamentals.py) | 由 `data.baostock_api.capture_fundamentals` 采集的季度财报与日线 | workspace/fundamentals/reports/交易日/代码 下的 基本面.md、metrics.json、statements.csv |

```mermaid
sequenceDiagram
    actor U as 调用方
    participant S as 日报或基本面脚本
    participant A as 数据适配器
    participant W as workspace
    participant F as features
    U->>S: 截至日期、股票或市场范围
    opt 联网模式
        S->>A: 查询日历和缺少的数据
        A->>W: 按实际交易日写入快照
    end
    S->>W: 读取当日快照并检查日期
    W-->>S: 行情、名单或已披露财报
    S->>F: 按范围和时间窗口计算
    F-->>S: 指标和缺失项
    S->>W: 写入报告及结构化结果
    S-->>U: 打印指标与可用的报告路径
```

### 在 Python 中组合通用接口

命令行和 Python 共用以下两个 `generate` 函数。函数写出相同的报告文件，同时返回结构化对象，便于后续计算。下例使用已缓存的实际交易日。

```python
from datetime import date
from src.reports import market_report, fund_flow

report = market_report.generate(date(2026, 12, 11), offline=True, with_turnover=True)
flow = fund_flow.generate(report.day, offline=True)
print(report.day, report.path, report.metrics["market"]["up_pct"])
print(flow.path, flow.data["net_by_sessions"]["5"])
```

| 接口 | 输入及行为 | 返回结果 |
|---|---|---|
| `market_report.generate(end, *, offline=False, refresh=False, with_turnover=False, root=MARKET)` | `end` 为截至日（`date`）。联网时查询交易日历，`with_turnover=True` 补取前五个交易日。离线时只读缓存，不能同时刷新 | `MarketReport` 含实际交易日 `day`、日报路径 `path`、指标 `metrics`、逐股记录 `stocks`、按指数和日期索引的收盘价 `closes` 与最近六个交易日范围内的广度 `breadth_by_day` |
| `fund_flow.generate(trading_day, *, offline=False, prefer_cache=False, root=MARKET)` | 传入上一步的 `report.day`。默认联网，`prefer_cache=True` 优先用同日快照，`offline=True` 禁止联网 | `FlowReport.path` 是 JSON 路径，`data` 与文件内容相同。累计窗口使用字符串键 `"1"`、`"5"`、`"20"`，单位为元 |

两个函数的 `root` 默认为 `workspace/market`，也可传入同一个自定义 `Path`。历史广度按各日可比日线筛选，当日另核交易名单。历史快照缺失或累计窗口不完整时，对应结果为 `None`。

### 市场分析的输入和输出

| --source | 默认从哪里读 | 文件约定 |
|---|---|---|
| csv，默认值 | `workspace/market/reports/<日期>/` | stocks.csv 包含 code、change_pct、volume、amount。metrics.json 的 date 与 coverage.included 用来核对日期和行数 |
| baostock-cache | `workspace/cache/market/data/<日期>/` | universe.json.gz 提供当日名单，bars.json.gz 提供原始日线。两个文件均为 market_report 生成的压缩 JSON |

可用 `--root "D:/my_reports"` 指向**包含日期子目录**的目录。两个入口通常来自同一上游，只能检查转换是否一致。csv 依赖上游已筛选样本，缓存入口按代码范围与状态筛选，缺少活跃股票日线时拒绝计算，未提供可比涨幅或参考价的记录不参与。

取 2026-12-11 本地样例，以下为实际输出的简写。指标保留更多小数。

```json
{
  "schema": "market/v1", "day": "2026-12-11", "source": "csv",
  "metrics": {
    "n": 5220, "up": 2837, "down": 2220, "flat": 163,
    "up_pct": 54.3487, "trin_volume": 1.3018, "trin_amount": 2.1169
  },
  "observation": "下跌组平均成交股数更高"
}
```

- **市场广度** up_pct 表示上涨家数占全部有效样本的百分比，平盘也在分母中。54.35 表示约 54.35% 的股票上涨。
- **股数版 TRIN** 等于下跌组平均成交股数除以上涨组平均成交股数。大于 1 说明下跌组平均成交股数更高。[经典定义](https://chartschool.stockcharts.com/table-of-contents/market-indicators/arms-index-trin)
- **金额版 TRIN** 用成交金额替换成交股数，是派生口径。两种 TRIN 都排除平盘。一边没有股票时两项均返回 null，只有金额缺失时股数版仍可用。
- 这一天上涨家数过半，同时下跌组平均成交更大。两种观察可以同时成立。该读数无法单独说明机构净卖出或明天会下跌。

## 2　模块图与依赖规则

```mermaid
flowchart TB
    U["调用方"] --> M["../scripts/market.py"]
    M --> R["reports/market_report、fund_flow"]
    U --> Q["../scripts/stock.py"]
    U --> G["reports/fundamentals"]
    G --> W
    G --> P
    Q --> H
    Q --> P
    Q --> X["data/tencent.py"]
    X --> W
    R --> H["data/baostock_api.py 与 eastmoney.py"]
    H --> W["data/storage.py 和 workspace"]
    R --> W
    R --> P["features/price.py、flow.py、financial.py"]
    R --> F
    U --> S["../scripts/example.py"]
    M --> A["data/base.py<br/>Backend 接口"]
    M --> F["features/breadth.py<br/>广度与 TRIN"]
    C["data/report_csv.py"] -. 实现 .-> A
    B["data/baostock_cache.py"] -. 实现 .-> A
    S --> E["backtests/engine.py<br/>交易日时钟和单股账户"]
    A --> T["contracts.py<br/>共享类型和单位"]
    F --> T
    E --> T
    S --> T
```

实线表示调用或依赖，虚线表示实现接口。快速查询的具体来源由 market 在入口创建，完整报告通过各自的采集函数和共享存储读写数据。**回调**就是把策略函数当作参数传入，引擎按天调用它。引擎代码无需知道 trend 或 buy_hold 这两个名字。

| 位置 | 对外接口 | 设计约束 |
|---|---|---|
| [contracts.py](contracts.py) | Row、Daily、Context、Decision、Policy | 只放共享类型。金额和价格用 Decimal，权重 0.5 表示 50% |
| [data/base.py](data/base.py) | Backend.cross_section(day) → 一组 Row | 每行一只股票。涨幅是百分数值，股数以股、金额以元计。新来源独立文件实现 |
| [data/csindex.py](data/csindex.py) | valuation_history(code, start, end) → list[IndexValuation] | 传入中证指数代码字符串及起止日期，按交易日升序返回日期、滚动市盈率（倍）和收盘点位 |
| [features/breadth.py](features/breadth.py) | breadth(rows) → 指标字典 | 输入必须同日期同范围。没有文件访问、行情请求或情绪阈值 |
| [backtests/engine.py](backtests/engine.py) | run(bars, policy, cash, lot) → 按日排列的字典列表 | 原始日线升序，单个标的。下单、成交、账户更新统一处理 |
| [../scripts/](../scripts/) | 三个命令入口 | 在这里组合通用模块，底层不反向导入脚本 |
| [reports/](reports/) | 组合市场、资金与个股报表 | 独立于命令行，可作为库导入 |

## 3　市场快速查询时序图

```mermaid
sequenceDiagram
    actor U as 调用方
    participant S as market 脚本
    participant B as 选定的 Backend
    participant F as breadth 函数
    U->>S: 交易日、来源、是否保存
    S->>B: cross_section(day)
    B->>B: 校验日期、代码、单位和缺值
    alt 文件缺失或校验失败
        B-->>S: 抛出异常
        S-->>U: 诊断信息和非零退出码
    else 样本可用
        B-->>S: 同一交易日的 Row 集合
        S->>F: breadth(rows)
        F-->>S: 涨跌平、广度、两版 TRIN
        S->>S: 生成解释，按需保存
        S-->>U: JSON 结果
    end
```

只想增加行业分析时，可在脚本侧准备行业名单，按同日成员对 rows 分组，逐组调用 breadth。指标层无需了解什么是银行或半导体。完整日报已在 market_report 中按当日行业归属分组，调用 report_breadth 计算扩展广度。不能用今天的行业名单代替历史名单。

## 4　回测时序图与字段

详见 [回测命令、策略格式与时序图](backtests/README.md)。现有命令使用 BaoStock，`test` 执行历史回测，`run` 只按最近完整交易日收盘数据判断下一交易日的信号。全市场只查买入，单股可用 `--held-days` 指定已持有的交易日数来查卖出。下图说明底层引擎的调用流程。

```powershell
$strategy = ".\strategies\short_term\relay.py"
python -m src.backtests test $strategy --code 002080 --days 120
python -m src.backtests test $strategy --days 120 --output workspace\all.csv
python -m src.backtests run $strategy --output workspace\matches.csv
python -m src.backtests run $strategy --code 002080
python -m src.backtests run $strategy --code 002080 --held-days 1
```

```mermaid
sequenceDiagram
    participant S as 脚本
    participant E as 回放引擎
    participant P as 策略函数
    participant L as 引擎内账户
    S->>E: run(日线, 策略, 初始现金, 每批股数)
    loop 每个交易日 D
        E->>L: 开盘尝试执行上日订单
        L-->>E: 实际股数、现金、成交或拒单
        E->>E: 收盘估值，截取截至 D 的历史
        E->>P: Context(day, closes, held)
        P-->>E: Decision(action, weight, reason)
        E->>E: 按收盘价估算股数，记录下一日订单
    end
    E-->>S: 逐日账户与信号日志
```

- **输入** bars 是由 Daily(day, open_raw, close_raw) 构成的元组。每个交易日只出现一次，按日期严格递增。示例由 [合成样本](../scripts/example.py) 提供 4 个虚构交易日、10,000 元和每批 100 股。100 股是本例参数，不适用于所有证券。
- **决策** ctx.closes 包含当天收盘价，ctx.held 是实际股数。target 指定目标比例，0 表示清仓。hold 保持实际股数，skip 表示没有足够证据。后两者均不发新单，weight 必须为 None。
- **执行** 按决策日收盘估算目标股数并向下取整，减当前股数得到 next_qty。下一日开盘尝试一次，资金不足则整单拒绝。最后一天的待单不成交，不强制平仓。
- **结果** day 标记交易日，order_from 是本次尝试来自哪一天，status 为 no_order、filled 或 insufficient_cash。filled_qty 正数表示买入，负数表示卖出。cash 是现金，held 是股数，equity 等于现金加持仓按当日收盘计算的价值。decision、reason 和 next_qty 是当天收盘后的新意图。引擎以 Decimal 保存金额。示例未计费用、滑点、分红送转和交易限制。

| 合成案例 | 检查账户变化 |
|---|---|
| trend | 第二天收盘 11 元，目标 50%，下单 400 股。第三天 12 元成交。第四天 9 元卖出，剩余 8,800 元 |
| buy_hold | 首日决定投入 50%，次日买 500 股，此后保持。期末 5,000 元现金加 4,500 元持仓，合计 9,500 元 |

## 5　新增策略的两种接口

**供命令行使用**　在任意目录创建独立文件，声明 `NAME`、`MIN_DAYS` 和 `decide(bars, held_days)`。使用 [策略文件格式](backtests/README.md) 中的模板，回测与筛选均按调用方传入的文件路径加载。

**直接调用底层引擎**　以下是手动管理目标仓位的 `Policy` 教学示例，供 `show` 或 `engine.run` 调用。它的签名和返回值与上述策略文件不同。

在项目根目录新建 `two_days.py`，粘贴下面的完整内容。这里用连续两天的收盘价比较，今天不低于昨天时持有 25%，否则清仓。阈值是接口演示参数。

```python
from decimal import Decimal
from src.contracts import Context, Decision
from scripts.example import show

def decide(ctx: Context) -> Decision:
    if len(ctx.closes) < 2:
        return Decision("skip", None, "warmup")
    weight = "0.25" if ctx.closes[-1] >= ctx.closes[-2] else "0"
    return Decision("target", Decimal(weight), "two_day_rule")

if __name__ == "__main__":
    show(decide)
```

从项目根目录执行 `python -B two_days.py`。首日历史不足，第二天收盘计划买入 200 股，第三天开盘买入、收盘计划卖出，第四天卖出后产生当日的新意图。无需改 contracts、引擎、注册表或其他脚本。删除该文件就能移除策略。

**替换行情时**可在自己的脚本内从经过核对的来源生成 Daily 元组，然后直接调用 `run(bars, decide, Decimal("10000"), lot=100)`。不要将现有复权等价单位直接当成真实股票成交价。正式研究历史绩效前，还需核对数据可得时点，并在回放中处理交易限制、费用和分红送转等公司行为。

## 6　什么时候需要修改底层

- 改阈值、选取指标、组合条件、仓位规则或文字解释，优先改所属脚本，附上输入样本和预期结果。
- 新来源先在 data 独立文件继承 Backend，标准化为 Row 后调用 validate，再在所需脚本中选择它。不要让 features 感知供应商字段名。
- 新通用公式先验证零分母、缺失、平盘、时间窗口和单位。确有复用价值后再放 features。只改某个策略时，无需扩展稳定模块。
- 修正账户算法或改变数据单位需要更新接口说明与[契约测试](../tests/test_contracts.py)。至少重跑未来数据不影响历史、拒单不扣钱、两种来源一致和策略替换测试。
