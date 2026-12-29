# 量化研究

每种工具使用独立子目录。进入对应工具的 README 查看环境准备、命令和报告位置。

| 工具 | 用途 | 入口 |
|---|---|---|
| [LightGBM](lightgbm/README.md) | 沪深日 K 选股、模拟持仓、每日跟踪和历史回测 | [使用指南](lightgbm/README.md) · [原理与训练推理](lightgbm/docs/原理与训练推理.md) · [研究命令与产物](lightgbm/docs/研究命令与产物.md) |
| [AlphaGen](AlphaGen/README.md) | 搜索可读的量价因子公式并组合评分 | `quant/AlphaGen/run.py` |
| [MASTER](MASTER/README.md) | 用市场状态调节个股特征，建模同日股票的相互关系 | `quant/MASTER/run.py` |
| [Kronos](Kronos/README.md) | 使用官方 Kronos-mini 权重编码日 K，再训练本地排序头 | `quant/Kronos/run.py` |
| [HIST](HIST/README.md) | 分解申万三级行业、隐含关联和个股特征 | `quant/HIST/run.py` |

## 目录约定

- `quant/<工具名>/` 放工具自己的入口、依赖、实验、测试与文档。新增工具时与 `lightgbm/` 并列，独立管理 Python 环境和模型版本。
- [项目公共模块](../src/) 提供行情与交易规则。多个工具共用的原始行情仍放在 `workspace/cache/`。
- 日报和验证记录放在 `workspace/`。LightGBM 沿用 `workspace/models/`，历史存档和链接保持有效。后续工具可以使用 `workspace/quant/<工具名>/`。
- 本地工具与训练产物不在网站仓库的发布清单里。迁移电脑时，需另行备份源码、模型与每日信号记录。

## 组合验证

[分批调仓、市场择时与多模型对照](portfolio/README.md) · [打开组合实验报告](../workspace/quant/portfolio/report.html)

使用四个工具的独立预测，每天轮换五分之一的初始资金，并复核较早时段。执行 `python quant/portfolio/run.py test` 重跑两段回测，`daily` 保存本地最新完整交易日的排名与当期目标仓位。请使用下文配置的量化环境。

## 日频研究的四个工具

直接打开 [四个模型的本地回测对比](../workspace/quant/report.html)。报告由本地行情和各模型的实际结果生成，包含累计收益、最大回撤、胜率、日均排名相关性、调仓起点和成本敏感性。以下命令都在投资分析项目根目录运行，不改变 LightGBM 的环境、数据或者模型。

### 日常运行

本机已具备运行环境。四个工具可以单独训练、评分和回测，无需启动其他工具。下面以 Kronos 为例，改成 AlphaGen、MASTER 或 HIST 即可。AlphaGen 采用原项目拼写。

```powershell
$py = ".\workspace\quant\venv\Scripts\python.exe"
& $py quant/Kronos/run.py daily
& $py quant/Kronos/run.py daily --all-stocks
& $py quant/Kronos/run.py daily --refresh --all-stocks
& $py quant/Kronos/run.py test
```

- `daily` 复用本地权重，只读最新完整日线及之前 34 个交易日，输出当日的原池排名。先看文件里的日期，离线数据可能早于当前日期。
- `daily --all-stocks` 在所有合格沪深股票上重新计算截面，输出单独的扩展排名。训练只使用高成交额股，扩展后的股票范围、同行和分数分布均有变化，原池回测无法验证这张扩展表。
- `--refresh` 通过 `src.data.stock_days.Quotes` 更新日历、日线和简称。按北京时间 18 时作为尝试当日数据的门槛，缺报会终止。日常刷新只补评分窗口。首次使用历史研究需单独执行下方数据准备。
- `train` 只做训练，`test` 用已保存的模型重测并生成原池评分，`all` 先训练再回测。省略动作时执行 `all`。要保留不同实验，请先另存结果。同一工具同一股票池的重跑会覆盖其对应文件。
- `--universe 200` 为每天入选的数量，`--top 10` 为持仓目标数，`--cost-bps 10` 为单边万分之十。不同股票池的模型分开保存。只改变持仓数、费用可直接用 `test`。放大训练池会显著增加注意力计算量和内存占用。
- `--device cpu` 为默认值，本机使用 CPU 版 PyTorch。安装 CUDA 版后，神经网络可选 `--device cuda`。AlphaGen 公式搜索和 Kronos 岭回归使用 CPU。

### 首次安装和复现

本次验证使用 Windows、Python 3.13、NumPy 2.5.1、pandas 3.0.5 和 PyTorch 2.8.0 CPU。以下示例新建独立环境，可根据需要只安装某个工具。Kronos 的依赖包含其他三者所需的公共库。

```powershell
python -m venv workspace/quant/research-env
$py = ".\workspace\quant\research-env\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r quant/Kronos/requirements.txt
& $py quant/_shared/data.py --end 2026-12-25 --refresh
foreach ($model in "AlphaGen","MASTER","Kronos","HIST") {
    & $py quant/$model/run.py all
    if ($LASTEXITCODE -ne 0) { throw $model }
}
& $py quant/compare.py
& $py quant/test_daily.py
```

现有本地库覆盖完整时，构建数据可以省略 `--refresh`。固定 `--end` 便于对齐本轮日期，省略后使用本地最新整日。仅刷新 `daily` 不会修改历史研究数据集。要延长回测，请重建数据集，再对各模型运行 `test` 和 `compare.py`。当训练样本签名变化时，程序拒绝复用旧权重，需先检查差异。换用其他股票池时，数据准备、各工具和汇总均传相同的 `--universe`。

数据来自 [src/data/model_history.py](../src/data/model_history.py) 及本地市场库。按整日优先使用 DuckDB，早期补充包采用 [固定历史版本](https://huggingface.co/datasets/qinglengfengbao/ashare-market-base/tree/9000debd4042a5438a97e1b3a323156407213b55)，校验哈希和重合日行情。申万按计入日期向后匹配，可能受事后修订影响。冷启动依赖数据源、重叠区间和网络仍可用。可用 `--source` 指定包含三份 parquet 和两份申万 xls 的历史数据目录，日常评分默认使用 `workspace/cache/quant/history`。本轮复用了本机已有原始文件的副本，无需 LightGBM 的模型、输出和环境。

### 时间规则与收益解释

1. 训练信号自 2024-01-02 开始。T+6 的兑现日期必须早于 2025-12-30，回测信号严格晚于该日。边界日不产生训练或测试信号，可作为未来窗口的已知历史。回测期间不调参、不更新权重。
2. 每个 T 日只用截至收盘的量价、市场和已生效的分类，按近 20 日平均成交额选前 200。连续 35 日有效且非 ST 才入池。历史简称只用于展示。Kronos 逐窗口编码，其余模型使用日收益、开盘缺口、实体、振幅、上下影、量比、成交额、换手、5 日和 20 日收益、20 日波动等特征。量比、成交额和换手采用对数变换。
3. 训练标签为次日开盘至第六个交易日开盘的收益排名。训练及日均 Rank IC 排除两端受限的标签。Rank IC 是每日模型分数与实际收益的 Spearman 相关系数的平均值。相邻标签有重叠，不能视为独立试验。
4. [组合回测](./_shared/evaluate.py) 独立逐日记账。每五个交易日发出一次调仓信号，T+1 开盘等权买入前 10，T+6 开盘卖出，允许同日换仓。买入受限则留现金，不用未来可成交名单补位。卖出受限则顺延到可成交的开盘。按当日参考前收衔接除权，原始成交价无法直接复算跨除权收益。每日收盘盯市计算最大回撤。
5. 允许零股，现金无利息。按普通沪深日线估计限价，忽略盘口、部分成交、特殊限价和市场冲击。连续入选也先卖再买，单边成本默认 0.1%。基准用同一股票池、同样日期和费用等权买入全部入池股票，不能代表上证指数或全市场收益。

### 文件位置

| 文件 | 内容 |
|---|---|
| `workspace/cache/quant/` | 原始历史副本、日频样本和冻结模型的编码缓存。删除后按需重建 |
| `workspace/quant/pretrained/` | 固定版本的 Kronos 官方文件 |
| `workspace/quant/<工具名>/n200/training.json` | 训练区间、样本数、市场变量归一化参数、训练集签名及种子 |
| `factors.json`、`weights.pt`、`head.npy` | 分别为 AlphaGen 因子池、MASTER 或 HIST 神经网络权重、Kronos 本地排序头 |
| `daily.csv`、`daily_all.csv` | 原池和扩展池最新评分。分数只在同模型同日同股票池内排序 |
| `scores.csv`、`ic.csv` | 每只股票的历史评分与可用的五日毛收益，以及按日排名相关性 |
| `trades.csv`、`nav.csv` | 逐笔成交和收盘净值。净收益以小数表示，未平仓卖出字段为 NA |
| `summary.json` | 业绩、交易限制统计、五个起点、零成本对照和数据版本 |
| `workspace/quant/report.html` | 四组一致口径的离线对比。各文件链接按相对路径解析，搬移时请保留子目录 |

