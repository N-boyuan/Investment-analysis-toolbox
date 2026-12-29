# LightGBM 沪深日 K 使用指南

收盘后运行一次，查看三套策略的模拟买卖信号、前十观察名单和往期表现。程序不连接券商，也不会自动下单。

[量化目录](../README.md) · [原理与训练推理](docs/原理与训练推理.md) · [研究命令、字段和产物清单](docs/研究命令与产物.md)

## 1. 每日运行

在投资分析项目根目录打开 PowerShell。已有本地环境、权重和行情时，执行下面一条命令即可。

```powershell
.\quant\lightgbm\.venv\Scripts\python.exe -B .\quant\lightgbm\daily.py
```

先看终端的**验证日期**。行情源连接失败时可能回退到本地最近完整交易日。日期早于目标交易日时，检查联网状态后重新运行。重复执行保留同日首次归档的名单。

| 需要完成的操作 | 在上面命令末尾追加 |
|---|---|
| 只用本地最新完整行情 | `--offline` |
| 更新历史验证，不生成当日排名 | `--verify-only` |
| 完全离线复核历史记录 | `--offline --verify-only` |

## 2. 打开结果

| 先看什么 | 文件 | 重点 |
|---|---|---|
| 有哪些买卖信号 | [三个模拟账户](../../workspace/models/strategies/index.html) | 先看是否暂停开仓，再看新增候选和已有模拟持仓的退出信号 |
| 前十和前几期的表现 | [TOP10 每日验证](../../workspace/models/top10/index.html) | 观察名单即使在暂停开仓日也可以有排名，核对收益时区分观察涨跌和实际模拟成交 |
| 三套方案历史表现 | [年度回测](../../workspace/models/strategies/annual.html) | 比较胜率、盈亏比、账户收益、最大回撤和夏普。点击报告中的明细链接查看交易和净值 |

报告链接在对应命令首次成功执行后可用。路径相对项目根目录，`$strategy` 为下表目录名，`$version` 为方案版本，`$date` 为信号日期。

| 方案 | 目录名 | 用途 |
|---|---|---|
| [稳健分批](strategies/steady/v1/strategy.json) | `steady` | 查看分批止盈及剩余持仓 |
| [动态分散](strategies/diversified/v1/strategy.json) | `diversified` | 查看每日整笔退出及多股分散的表现 |
| [集中进取](strategies/focused/v1/strategy.json) | `focused` | 每批最多 10 只，便于与动态分散比较集中度 |

- `workspace/models/strategies/$strategy/$version/signals/$date.csv` 保存 200 只候选。看 `rank` 查排名，`selected` 查新增候选。实际模拟买入以 `trades.csv` 为准。
- 同一方案的 `nav.csv` 是账户净值。稳健分批另有 `legs.csv`。动态方案有持仓判断时写入 `holding/$date.csv`，`reconstructed` 标记漏跑后重建的预测。
- `workspace/models/top10/records/$date.csv` 是首次观察名单。`top10/summary.csv` 和 `top10/validation.csv` 分别是逐期汇总和单股跟踪。盈利估计不能直接当作账户实际胜率。

## 3. 校验和回测

以下命令仍在项目根目录执行。历史回测读取已有滚动预测，无需重训。

```powershell
# 校验三套封存方案
.\quant\lightgbm\.venv\Scripts\python.exe -B .\quant\lightgbm\profiles.py verify
# 只校验集中进取
.\quant\lightgbm\.venv\Scripts\python.exe -B .\quant\lightgbm\profiles.py verify --strategy focused
# 只更新三套账户，使用本地数据
.\quant\lightgbm\.venv\Scripts\python.exe -B .\quant\lightgbm\profiles.py daily
# 重放年度基准并生成 HTML
.\quant\lightgbm\.venv\Scripts\python.exe -B .\quant\lightgbm\profiles.py compare
```

本工具专注 30 个交易日以内的短线策略。三个正式方案的主动持仓上限仍为 20 日，30 日方案仅用于对照研究。停牌或跌停等原因可能推迟实际成交。复现已有实验时，从项目根目录执行以下命令。终端会输出报告路径。

```powershell
Set-Location .\quant\lightgbm
.\.venv\Scripts\python.exe -B -m research.horizon compare
```

需要重新训练、核对某个字段或查找旧版本的回测明细时，见[研究命令与产物](docs/研究命令与产物.md)。

## 4. 首次安装或迁移电脑

已有可用的 `.venv` 可以跳过安装。以下以本地使用的 Python 3.13 为例，在项目根目录运行。

```powershell
python -m venv .\quant\lightgbm\.venv
.\quant\lightgbm\.venv\Scripts\python.exe -m pip install -r .\quant\lightgbm\requirements.txt
```

安装依赖后还需要下列本地文件。只复制项目公开仓库或 Python 环境，无法恢复已训练的方案。

- `quant/lightgbm/strategies/` 保存三套方案的配置、模型、校验清单和封存源码。
- `quant/lightgbm/artifacts/` 保存共享样本、申万行业资料、研究权重和滚动预测。每日 TOP10 也使用这里的文件。
- `workspace/cache/db/market.duckdb` 提供行情。日常评分至少需要最近 21 个完整交易日和名单，重放历史账户还需要更早的日线。
- `workspace/models/` 保留历史报告、首次信号与验证记录。迁移时请一并备份，尤其是 `signals/`、`holding/` 和 `top10/records/`。
