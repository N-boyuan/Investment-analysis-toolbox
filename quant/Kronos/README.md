# Kronos 日频选股

在投资分析项目根目录运行下面的 PowerShell 命令。本机已准备好研究环境，也可以独立安装本目录的 [requirements.txt](requirements.txt)。每个命令都只运行 Kronos。

```powershell
$py = ".\workspace\quant\venv\Scripts\python.exe"
& $py quant/Kronos/run.py all
& $py quant/Kronos/run.py train
& $py quant/Kronos/run.py test
& $py quant/Kronos/run.py daily
& $py quant/Kronos/run.py daily --all-stocks
```

首次使用执行 `all` 即可。其余命令分别用于重新训练、复用已存模型回测、最近完整快照的原池评分、所有合格沪深股票的扩展评分。显式加 `--refresh` 才会联网更新日线。日常评分无需重训。

结果在 [workspace/quant/Kronos/n200](../../workspace/quant/Kronos/n200/)。查看 [日评分](../../workspace/quant/Kronos/n200/daily.csv)、[扩展评分](../../workspace/quant/Kronos/n200/daily_all.csv)、[回测摘要](../../workspace/quant/Kronos/n200/summary.json) 和 [成交记录](../../workspace/quant/Kronos/n200/trades.csv)。不同模型的评分量纲不同，按同日同池名次解读。

## 权重与本地训练

代码与分词器来自 [Kronos 官方项目](https://github.com/shiyu-coder/Kronos)。[Kronos-mini](https://huggingface.co/NeoQuasar/Kronos-mini/tree/f4e68697d9d5aed55cef5c96aabc3376bcad9f81) 和 [Kronos-Tokenizer-2k](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k/tree/26966d0035065a0cae0ebad7af8ece35bc1fb51c) 使用 2025 年 9 月的权重版本。首次编码按 [encoder.py](encoder.py) 中的固定版本下载官方 Python 文件、MIT 许可、配置和 safetensors 文件，并验证 SHA-256。源码版本为 [369bc0a](https://github.com/shiyu-coder/Kronos/tree/369bc0a70ed81565011ad95f331e5a3947b7c85f)。

对单只股票的 16 日开高低收、成交量和成交额逐窗口标准化，加入交易日历时间编码。冻结官方分词器和主模型，取最后一步的 256 维隐向量做同日截面标准化。仅用分界日前的标签拟合岭回归排序头 `head.npy`。本工具做截面排序，没有生成未来价格路径，也没有重训基础模型。上游预训练样本未逐条审计。

模型保存在 `workspace/quant/pretrained`。编码缓存键由官方版本、窗口数据和时间戳计算，保存在 `workspace/cache/quant`。历史首次编码需要额外时间，`training.json` 的耗时只记录当次运行，命中缓存时不含第一次编码。

数据、时间隔离、交易规则和安装步骤见 [量化研究总览](../README.md)。
