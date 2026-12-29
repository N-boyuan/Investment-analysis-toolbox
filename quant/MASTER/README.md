# MASTER 日频选股

在投资分析项目根目录运行下面的 PowerShell 命令。本机已准备好研究环境，也可以独立安装本目录的 [requirements.txt](requirements.txt)。每个命令都只运行 MASTER。

```powershell
$py = ".\workspace\quant\venv\Scripts\python.exe"
& $py quant/MASTER/run.py all
& $py quant/MASTER/run.py train
& $py quant/MASTER/run.py test
& $py quant/MASTER/run.py daily
& $py quant/MASTER/run.py daily --all-stocks
```

首次使用执行 `all` 即可。其余命令分别用于重新训练、复用已存模型回测、最近完整快照的原池评分、所有合格沪深股票的扩展评分。显式加 `--refresh` 才会联网更新日线。日常评分无需重训。

结果在 [workspace/quant/MASTER/n200](../../workspace/quant/MASTER/n200/)。查看 [日评分](../../workspace/quant/MASTER/n200/daily.csv)、[扩展评分](../../workspace/quant/MASTER/n200/daily_all.csv)、[回测摘要](../../workspace/quant/MASTER/n200/summary.json) 和 [成交记录](../../workspace/quant/MASTER/n200/trades.csv)。不同模型的评分量纲不同，按同日同池名次解读。

## 如何利用市场信息

参照 [MASTER 作者实现](https://github.com/SJTU-DMTai/MASTER)，本地重新实现轻量版本。市场输入覆盖沪深股票的等权收益、收益离散度、上涨比例、市场总成交额对数和 20 日累计对数收益均值。用训练期均值与标准差归一化后，通过门控网络改变 12 个股票特征的权重。

每只股票取 16 日窗口，先在时间轴做自注意力，再在同一信号日的股票之间做注意力，最后用最近时点查询整个窗口。隐层宽度 16，2 个头，两个方向各一层。使用 AdamW 训练 5 轮，目标为未来五个交易日开盘到开盘的收益排名。模型输出能反映市场条件与同日股票之间的相关性，无法直接解释某次上涨的原因。

参数保存在 `weights.pt`。门控输入的均值与标准差保存在 `training.json`。特征集与论文的实验配置不同。

数据、时间隔离、交易规则和安装步骤见 [量化研究总览](../README.md)。
