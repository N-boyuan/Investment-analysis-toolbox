# HIST 日频选股

在投资分析项目根目录运行下面的 PowerShell 命令。本机已准备好研究环境，也可以独立安装本目录的 [requirements.txt](requirements.txt)。每个命令都只运行 HIST。

```powershell
$py = ".\workspace\quant\venv\Scripts\python.exe"
& $py quant/HIST/run.py all
& $py quant/HIST/run.py train
& $py quant/HIST/run.py test
& $py quant/HIST/run.py daily
& $py quant/HIST/run.py daily --all-stocks
```

首次使用执行 `all` 即可。其余命令分别用于重新训练、复用已存模型回测、最近完整快照的原池评分、所有合格沪深股票的扩展评分。显式加 `--refresh` 才会联网更新日线。日常评分无需重训。

结果在 [workspace/quant/HIST/n200](../../workspace/quant/HIST/n200/)。查看 [日评分](../../workspace/quant/HIST/n200/daily.csv)、[扩展评分](../../workspace/quant/HIST/n200/daily_all.csv)、[回测摘要](../../workspace/quant/HIST/n200/summary.json) 和 [成交记录](../../workspace/quant/HIST/n200/trades.csv)。不同模型的评分量纲不同，按同日同池名次解读。

## 如何表达行业与股票关系

参照 [HIST 作者项目](https://github.com/Wentao-Xu/HIST)，本地重新实现轻量版本。用单层 32 维 GRU 编码 16 日量价窗口。显式概念按信号日已经计入的申万三级行业等权汇聚，再按相似度把行业特征传回个股。遇到缺失归属时，不把未知股票合成为一个行业。

扣除显式概念后，找每只股票残差最相似的正相关邻居，形成隐含概念。最终把显式行业、隐含概念、个股残差三个预测相加。使用 AdamW 训练 5 轮，参数保存在 `weights.pt`。

当前显式关系是申万三级行业。没有引入产业链供销关系、新闻或概念板块。相似度高不代表有真实业务往来。分类文件按计入日期连接，无法完全排除事后修订。

数据、时间隔离、交易规则和安装步骤见 [量化研究总览](../README.md)。
