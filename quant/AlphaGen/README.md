# AlphaGen 日频选股

在投资分析项目根目录运行下面的 PowerShell 命令。本机已准备好研究环境，也可以独立安装本目录的 [requirements.txt](requirements.txt)。每个命令都只运行 AlphaGen。

```powershell
$py = ".\workspace\quant\venv\Scripts\python.exe"
& $py quant/AlphaGen/run.py all
& $py quant/AlphaGen/run.py train
& $py quant/AlphaGen/run.py test
& $py quant/AlphaGen/run.py daily
& $py quant/AlphaGen/run.py daily --all-stocks
```

首次使用执行 `all` 即可。其余命令分别用于重新训练、复用已存模型回测、最近完整快照的原池评分、所有合格沪深股票的扩展评分。显式加 `--refresh` 才会联网更新日线。日常评分无需重训。

结果在 [workspace/quant/AlphaGen/n200](../../workspace/quant/AlphaGen/n200/)。查看 [日评分](../../workspace/quant/AlphaGen/n200/daily.csv)、[扩展评分](../../workspace/quant/AlphaGen/n200/daily_all.csv)、[回测摘要](../../workspace/quant/AlphaGen/n200/summary.json) 和 [成交记录](../../workspace/quant/AlphaGen/n200/trades.csv)。不同模型的评分量纲不同，按同日同池名次解读。

## 如何挖掘与复用公式

参照 [AlphaGen 作者项目](https://github.com/ICT-FinD-Lab/alphagen)。本地轻量实现用四个分类分布分别选择算子、输入字段、第二个字段和观察窗口，通过 REINFORCE 更新策略。采用固定长度文法，省去原项目的复杂表达式生成和 PPO 训练，搜索空间相应减小。

- 窗口取 3、5、10 或 16 日。均值、标准差、变化作用于第一个字段，变化指窗口末值减去首值。相关是两个字段的窗口标准化乘积均值。
- 乘积和差使用第一个字段的当日截面标准分与第二个字段的窗口均值截面标准分。每个公式的结果再在当日股票间做排名和标准化。
- 前 75% 的训练日期用于估计组合系数，内部验证前留出 6 个信号日。按验证段中组合分数与收益排名的相关系数增量奖励公式。剔除与入池因子绝对相关性超过 0.9 的候选，最多选 8 条，再用全部训练样本做岭回归。
- `factors.json` 中 `tried` 是候选数量，`inner_score` 是反复用于筛选的内部验证分数，有选择偏差。最终效果应看未参与筛选的后段回测。

下例在项目根目录用同一笔数据提取某条因子，供其他研究使用。用已选公式做新的样本外验证时，应从本次训练截止日之后开始。

```python
import json, sys
sys.path.insert(0, "quant")
from _shared.data import HOME, latest
from AlphaGen.run import formula

pool = json.loads((HOME / "AlphaGen/n200/factors.json").read_text(encoding="utf-8"))
data = latest(200)
factor = pool["factors"][0]
values = formula(data["x"], factor["tokens"])[0]
print(factor["formula"], dict(zip(data["codes"][data["cols"][0]], values)))
```

数据、时间隔离、交易规则和安装步骤见 [量化研究总览](../README.md)。
