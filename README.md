# Optiver 订单簿波动率预测 | Forecasting the Next Ten Minutes of Realized Volatility

[中文](#中文) · [English](#english) · [全量模型对照 / Results](results/comparison/metrics.csv)

## 中文

同样的十个一分钟片段，按原顺序交给模型，能比打乱后预测得更准吗？在 Optiver 的 **112 只股票、428,932 个样本**上，保留顺序使 CNN 的总体相对误差指标 RMSPE 降低了 **1.85%**。把股票分开看，112 只中有 **110 只**受益。扩展到 19 种方法后，市场 + 股票嵌入 GRU 的平均 RMSPE 最低（0.224130），较原 GRU 降低 5.26%。[优化实验](#optimization)

![真实盘口示例。十分钟加权价格走势，以及下一窗口的 GRU 预测 0.389% 和实际波动率 0.414%。](results/forecast-window.png)

以训练标签表的第一条记录为例。图左是股票 0 在窗口 5 内的一档加权价格相对首笔报价的变化，单位为基点。模型还看到了同期的盘口深度、价差和成交。用其他窗口训练的 GRU 对接下来十分钟给出 **0.389%** 的波动率预测，事后观测为 **0.414%**。下文的模型成绩覆盖全部样本。[示例图生成代码](exhibit.py)

<a id="optimization"></a>

### 换网络，还是增加市场信息？

在同样的 112 只股票和 3,830 个验证窗口上，我们分别改变网络结构、可见信息和预测目标。所有模型仍然只观察前十分钟。下面按训练种子分别对全部折外预测计算 RMSPE，最后对三个分数取平均；数值越小越好。

| 方法 | 种子 42 | 种子 43 | 种子 44 | 平均 RMSPE |
|---|---:|---:|---:|---:|
| 市场 + 股票嵌入 GRU | 0.224941 | 0.224723 | 0.222725 | 0.224130 |
| 市场 + 股票嵌入 GRU（权重平均） | 0.224179 | 0.224989 | 0.223344 | 0.224170 |
| 三模型等权组合 | 0.224278 | 0.223306 | 0.225214 | 0.224266 |
| 市场自注意力 | 0.227498 | 0.225537 | 0.227423 | 0.226819 |
| 市场 TCN | 0.227271 | 0.224847 | 0.228499 | 0.226872 |
| 市场比率 GRU | 0.227779 | 0.226595 | 0.228195 | 0.227523 |
| 市场 GRU | 0.227239 | 0.227243 | 0.228711 | 0.227731 |
| GRU + 仅市场波动率 | 0.232507 | 0.230800 | 0.232606 | 0.231971 |
| 股票嵌入 GRU | 0.235995 | 0.233286 | 0.233669 | 0.234317 |
| 原 GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| 比率 GRU | 0.238398 | 0.236216 | 0.236532 | 0.237049 |
| 扩张卷积 TCN | 0.238326 | 0.238850 | 0.237974 | 0.238383 |
| 自注意力 | 0.239092 | 0.237333 | 0.238807 | 0.238411 |

**平均分最低的是市场 + 股票嵌入 GRU，RMSPE 为 0.224130，比原 GRU 低 5.26%。** 相同 GRU 加入两个市场通道后，误差降低 3.74%（按时间窗口配对重采样的 95% 区间为 3.26%–4.16%），在 9/9 次折与种子配对、110/112 只股票上得分更低。只换单股网络时，TCN 和自注意力的均值分别为 0.238383 和 0.238411，均高于原 GRU。市场嵌入 GRU 的最后一轮得分为 0.224130，平均最后四轮权重后为 0.224170。

另外固定训练种子 42，将分折种子从 42 改为 314159。原 GRU、市场 GRU 和权重平均的市场嵌入 GRU 分别得到 0.236213、0.227732、0.224665。这次重分折继续使用原有 428,932 条样本。原划分中排名第一的市场与股票嵌入 GRU 在新划分中得到 **0.224835**。[重分折验证](results/resplit/metrics.csv) · [首名模型复验](results/resplit-winner/metrics.csv)

![同一网络在单股和同期市场特征下的平均 RMSPE](results/comparison/market-context.png)

| 对照 | 具体做法 |
|---|---|
| 扩张卷积（TCN） | 用宽度为 3、扩张率为 1、2、4 的三层因果卷积和残差连接，在最后一步读出预测。感受野覆盖全部十分钟。[Bai 等](https://arxiv.org/abs/1803.01271) |
| 自注意力 | 将六个特征投影到 32 维，加可学习分钟位置，用一层四头自注意力编码器对十个已观测片段建模，平均池化后预测。[Vaswani 等](https://arxiv.org/abs/1706.03762) |
| 同期市场信息 | 每个 `time_id` 的每一分钟，按当时有该窗口的股票（含本股）计算波动率和相对价差中位数，给单股序列添加两个通道。应用时需要能同步获得这批股票的观察窗。[Optiver 横截面特征实例](https://github.com/scottgrew/optiver-volatility) |
| 比率目标 | GRU 学习“下一窗口波动率 / 当前窗口波动率”，输出后乘回当前尺度。分母下限为训练折目标中位数的 10%，以处理盘口价格不变的窗口。该变换保留相对误差损失。[比率目标实例](https://github.com/scottgrew/optiver-volatility) |
| 股票嵌入 | 将训练折见过的匿名股票 ID 映射为 8 维可学习向量，把它与每分钟的市场及单股特征拼接。这个比较衡量已知股票在未见窗口的效果。[Guo 与 Berkhahn](https://arxiv.org/abs/1604.06737) |
| 权重平均 | 在市场信息与股票嵌入 GRU 的同一训练轨迹上，等权平均第 5–8 轮结束时的网络参数，使用相同的 Adam、学习率和总步数。[Izmailov 等的权重平均方法](https://arxiv.org/abs/1803.05407) |
| 等权组合 | 对同期市场版 GRU、TCN、自注意力在同一折、同一种子下的三个预测取算术平均，权重固定为各三分之一。 |

单股 GRU、TCN、自注意力模型分别有 3,873、9,569、9,121 个参数，训练预算与原实验相同。市场版 GRU 另做了仅添加市场波动率的对照，用来估计再加入市场价差的增量。

三个训练种子复用相同的分折。配对区间在每个验证折内以整个 `time_id` 为单位有放回抽样 2,000 次，每次对所有模型和种子使用相同的窗口，并按实际行数汇总平方相对误差。区间描述这批已训练模型对窗口抽样的敏感性。各方案在同一交叉验证上比较，另一次独立时间检验仍需要有可靠时间戳的数据。[逐种子与分组指标](results/comparison/metrics.csv) · [配对区间与逐股胜数](results/comparison/paired.csv) · [逐折成绩](results/comparison/folds.csv)

如果按预测时已经可见的市场状态分组，低、中、高波动窗口中市场 GRU 相对原 GRU 的误差降幅分别为 2.43%、2.80% 和 6.45%。市场状态取当前窗口各股已实现波动率的中位数，再按每折训练窗口的三分位点划组。[按可观测市场状态比较](results/comparison/market-states.csv)

<a id="minute-order"></a>

### 分钟顺序的作用有多大？

用同样的 CNN 做两次实验：一次按顺序读入十个片段，另一次把每条样本的片段独立打乱后重新训练。每分钟的六个特征始终一起移动，两组使用相同的验证窗口和训练种子。

![左图比较固定三折和三个种子。右图展示按误差降幅排序的 112 只股票，零线以下有两只。](results/minute-order.png)

**九次同折、同种子的比较，按序 CNN 全部胜出。** 左图每个点表示一次配对，误差降幅为 1.31% 至 2.42%。九次比较复用了同一套窗口划分。

**逐只股票看，改善的中位数为 2.16%。** 右图每个点代表一只股票。顺序贡献最大的是股票 14（误差下降 6.25%）。股票 31 和 110 则分别上升 2.78% 和 0.11%。逐股降幅先按股票、种子计算折外 RMSPE，再对三个种子的分数取均值，最后计算相对打乱顺序模型的改善。首页的 1.85% 使用全部样本汇总，两者权重不同。[112 只股票的明细](results/minute-order-by-stock.csv)

<a id="scores"></a>

### 基准实验的七种方法

RMSPE 越低越好。每个种子的分数都在三折的全部折外预测上计算。**GRU 和 LSTM 的平均分只差 0.000085**：LSTM 在种子 42 和 44 上第一，GRU 凭借在种子 43 上的优势取得最低平均误差。

| 方法 | 种子 42 | 种子 43 | 种子 44 | 平均 RMSPE |
|---|---:|---:|---:|---:|
| GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| LSTM | 0.236892 | 0.236609 | 0.236467 | 0.236656 |
| CNN | 0.239173 | 0.238077 | 0.238230 | 0.238493 |
| LightGBM | 0.240418 | 0.240418 | 0.240418 | 0.240418 |
| MLP | 0.242533 | 0.242020 | 0.243207 | 0.242587 |
| 打乱顺序的 CNN | 0.243410 | 0.242533 | 0.243020 | 0.242988 |
| 当前窗口波动率 | 0.341354 | 0.341354 | 0.341354 | 0.341354 |

按每折训练标签的三分位点划分波动区间，GRU 在低、高波动组取得最低平均误差，LightGBM 在中波动组略优于 LSTM（0.213092 对 0.213187）。下图每格表示该组模型相对“沿用当前窗口波动率”的误差降幅。[原始指标](results/summary.csv)

![低、中、高波动组中各模型相对于当前窗口基线的 RMSPE 降幅。](results/volatility-regimes.png)

### 实验怎么做

#### 从盘口到特征

每条样本由 `(stock_id, time_id)` 唯一标识。预处理按股票读取盘口和成交 Parquet，把观察窗压缩为 **10 个一分钟片段 × 6 个特征**。每分钟计算一档盘口加权价格（WAP）的已实现波动率、平均相对买卖价差、平均盘口量不平衡、报价更新次数、成交量和成交订单数。后三项取 `log1p`。无更新的分钟相应特征填零。跨分钟的连续报价收益计入后一个报价所在分钟。[特征实现](prepare.py) · [Optiver 赛事数据](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data)

| 方法 | 如何使用这十分钟 |
|---|---|
| 当前窗口波动率 | 对十个分钟波动率取平方和的平方根，直接预测下一窗口。 |
| LightGBM、MLP | 将特征按顺序摊平为 60 列。LightGBM 用与目标平方成反比的样本权重，MLP 用 32 个隐藏单元。 |
| CNN | 两层核宽为 3 的一维卷积提取相邻分钟模式，保留位置后输出一个波动率预测。 |
| GRU、LSTM | 按顺序读取十个片段，将最后一分钟的 32 维隐藏状态映射为预测。 |
| 打乱顺序的 CNN | 在每条样本内部独立排列十个片段，保留每分钟的六个特征，以相同 CNN 配置重新训练并验证。 |

#### 验证方法与局限

- **拆分单位是时间窗口。** 按 `time_id` 固定分成三折，同一窗口的全部股票在同一折。三个验证折各含 1,277、1,277、1,276 个窗口。赛事打乱了时间编号，因此这些分数衡量模型对未见窗口的泛化能力；检验按真实日期向前预测还需要可靠时间戳。[主办方数据说明](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/249752)
- **指标按样本计算。** RMSPE 是各样本相对误差平方的均值再开平方，即 `sqrt(mean(((prediction - target) / target)²))`。相同大小的绝对误差对低波动样本影响更大。低、中、高波动组的阈值取自每折训练标签的三分位数，汇总时按验证样本的真实波动率归组。
- **训练与比较。** 折划分、分钟置乱和 LightGBM 种子固定为 42。神经网络训练种子为 42、43、44，改变初始化和批次顺序。每折仅用训练数据估计各通道均值、标准差及目标中位数。网络使用 Softplus 输出和相对平方误差，Adam 学习率 0.001，批量 512，训练 8 轮。LightGBM 用 200 轮、学习率 0.05。[训练实现](train.py)
- **结论范围。** 三个种子共用同一组验证样本，刻画这一折划分下的训练波动。CNN 对照同时改变分钟的位置和相邻关系，因此它衡量保留完整分钟顺序的收益。这里报告的是竞赛训练集的折外成绩。

<a id="reproduce"></a>

### 在本地复现

从赛事页下载数据并解压到 `data/optiver-kaggle/`。该目录下应直接包含 `train.csv`、`book_train.parquet/` 和 `trade_train.parquet/`，保留股票分区。本次计算使用 Kaggle 上的社区副本。[官方赛事](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data) · [实际使用的数据源](https://www.kaggle.com/datasets/akshaymairal/optiver-realized-volatility)

在仓库根目录打开 PowerShell。实测环境为 Windows、Python 3.12.14、PyTorch 2.10.0+cu128 和 RTX 5060 Laptop GPU（驱动 573.01）。神经网络使用 CUDA，特征计算和 LightGBM 使用 CPU。特征准备好后，原七种方法在三个种子上的训练和导出合计约 15 分 22 秒。[依赖版本](requirements.txt) · [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)

```powershell
uv venv --python 3.12 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r requirements.txt
uv pip install --python $py 'torch==2.10.0+cu128' --index-url https://download.pytorch.org/whl/cu128
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```

```powershell
& $py prepare.py --data data/optiver-kaggle --output features.npz
if ($LASTEXITCODE -ne 0) { throw 'Feature preparation failed' }
foreach ($seed in 42, 43, 44) {
    & $py train.py --features features.npz --output "results/seed-$seed" --device cuda --folds 3 --epochs 8 --seed 42 --training-seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
& $py summarize.py
if ($LASTEXITCODE -ne 0) { throw 'Metric summary failed' }
& $py exhibit.py
```

在上述基准实验之后，按下列命令运行扩展对照、重分折检验和配对汇总。

```powershell
$runs = [ordered]@{
    extensions = @('market_gru', 'tcn', 'attention')
    ablations = @('market_tcn', 'market_attention', 'ratio_gru', 'market_ratio_gru', 'market_stock_gru', 'market_rv_gru')
    identity = @('stock_gru', 'market_stock_gru_swa')
}
foreach ($seed in 42, 43, 44) {
    foreach ($run in $runs.GetEnumerator()) {
        $models = $run.Value
        & $py train.py --features features.npz --output "results/$($run.Key)/seed-$seed" --models @models --device cuda --folds 3 --epochs 8 --seed 42 --training-seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $($run.Key), seed $seed" }
    }
}
& $py train.py --features features.npz --output results/resplit --models gru market_gru market_stock_gru_swa --device cuda --folds 3 --epochs 8 --seed 314159 --training-seed 42
if ($LASTEXITCODE -ne 0) { throw 'Split sensitivity run failed' }
& $py train.py --features features.npz --output results/resplit-winner --models market_stock_gru --device cuda --folds 3 --epochs 8 --seed 314159 --training-seed 42
if ($LASTEXITCODE -ne 0) { throw 'Top model sensitivity run failed' }
& $py compare_models.py
```

`summarize.py` 汇总指标并生成波动分组图。`exhibit.py` 读取原始盘口和各轮本地生成的 `predictions.csv`，重建窗口示例、顺序对照图和逐股明细。[种子 42 的逐折结果](results/seed-42/fold_metrics.csv) · [种子 43](results/seed-43/fold_metrics.csv) · [种子 44](results/seed-44/fold_metrics.csv)

---

## English

Does it help to keep ten one-minute summaries of quotes and trades in sequence? Across **112 stocks and 428,932 labeled observations** from the Optiver competition, preserving minute order reduced the CNN’s pooled RMSPE by **1.85%**. The ordered model also had lower error on **110 of 112 stocks** when scored individually. Across 19 methods, the best mean RMSPE is 0.224130 from the Market + stock-embedding GRU, a 5.26% reduction from the original GRU. [Model optimization](#optimization-en)

![An observed order-book window and the GRU forecast for the following ten minutes.](results/forecast-window.png)

This is the first entry in the training label file. The line traces the best-level weighted price of stock 0 in window 5, in basis points relative to its first quote. The model also saw spread, depth imbalance and trades over those ten minutes. Trained on other windows, the GRU forecast **0.389%** realized volatility for the next ten minutes. The observed value was **0.414%**. The comparisons below use all labeled observations. [Figure code](exhibit.py)

<a id="optimization-en"></a>

### Architecture or market context?

We changed the network, the information available and the target parameterization on the same 112 stocks and 3,830 validation windows. All predictors observe the first ten minutes only. Each score below averages three training seeds, after pooling out-of-fold errors across all observations within each seed. Lower RMSPE is better.

| Method | Seed 42 | Seed 43 | Seed 44 | Mean RMSPE |
|---|---:|---:|---:|---:|
| Market + stock-embedding GRU | 0.224941 | 0.224723 | 0.222725 | 0.224130 |
| Market + stock-embedding GRU (averaged weights) | 0.224179 | 0.224989 | 0.223344 | 0.224170 |
| Equal-weight market blend | 0.224278 | 0.223306 | 0.225214 | 0.224266 |
| Market attention | 0.227498 | 0.225537 | 0.227423 | 0.226819 |
| Market TCN | 0.227271 | 0.224847 | 0.228499 | 0.226872 |
| Market ratio GRU | 0.227779 | 0.226595 | 0.228195 | 0.227523 |
| Market GRU | 0.227239 | 0.227243 | 0.228711 | 0.227731 |
| GRU + market volatility only | 0.232507 | 0.230800 | 0.232606 | 0.231971 |
| Stock-embedding GRU | 0.235995 | 0.233286 | 0.233669 | 0.234317 |
| Original GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| Ratio GRU | 0.238398 | 0.236216 | 0.236532 | 0.237049 |
| Dilated TCN | 0.238326 | 0.238850 | 0.237974 | 0.238383 |
| Self-attention | 0.239092 | 0.237333 | 0.238807 | 0.238411 |

**Market + stock-embedding GRU has the lowest mean RMSPE at 0.224130, 5.26% below the original GRU.** Adding the two market channels to the same GRU reduces error by 3.74% (paired window-bootstrap 95% interval 3.26%–4.16%), winning 9/9 fold–seed pairs and 110/112 stocks. Changing only the stock-level backbone gives 0.238383 for the TCN and 0.238411 for attention, both above the original GRU. The market GRU with stock embeddings scores 0.224130 with final-epoch weights and 0.224170 after averaging the last four checkpoints.

A separate sensitivity run fixes training seed 42 and changes the window split seed from 42 to 314159. Original GRU, market GRU and the weight-averaged market GRU with stock embeddings score 0.236213, 0.227732 and 0.224665 respectively. The alternative partition reuses the original 428,932 observations. The market GRU with stock embeddings, which ranked first on the original partition, scores **0.224835** on this split. [Alternative split](results/resplit/metrics.csv) · [Top model on the alternative split](results/resplit-winner/metrics.csv)

![Mean out-of-fold RMSPE with and without contemporaneous market features](results/comparison/market-context.png)

| Comparison | Implementation |
|---|---|
| Dilated TCN | Three residual causal convolutions use kernel width 3 and dilations 1, 2 and 4. The final step covers the full ten-minute input. [Bai et al.](https://arxiv.org/abs/1803.01271) |
| Self-attention | Project inputs to 32 dimensions, add learned minute positions, apply one four-head encoder layer to the ten observed steps, then mean-pool. [Vaswani et al.](https://arxiv.org/abs/1706.03762) |
| Market context | Append two cross-stock medians per minute and `time_id`: realized volatility and relative spread. Each median includes all available stocks in that window, including the focal stock. This requires synchronized observations at prediction time. [Optiver cross-sectional feature example](https://github.com/scottgrew/optiver-volatility) |
| Ratio target | Train a GRU to predict next-window volatility divided by observed volatility, then rescale its output. A floor of 10% of the training fold's median target handles flat windows. This parameterization preserves squared relative error. [Ratio-target example](https://github.com/scottgrew/optiver-volatility) |
| Stock embedding | Learn an eight-dimensional vector for each stock ID seen in training and append it to the stock and market features at every minute. This tests familiar stocks on unseen windows. [Guo and Berkhahn](https://arxiv.org/abs/1604.06737) |
| Weight averaging | For the market GRU with stock embeddings, equally average the weights at the end of epochs 5–8. Adam, the learning rate and total optimizer steps stay fixed. [Weight averaging, Izmailov et al.](https://arxiv.org/abs/1803.05407) |
| Equal-weight blend | Average predictions from the market GRU, TCN and attention model within each seed and fold. Each receives a fixed one-third weight. |

The stock-only GRU, TCN and attention models have 3,873, 9,569 and 9,121 parameters respectively and use the original training budget. An additional GRU receives only the market volatility channel alongside the stock inputs to measure the incremental benefit of adding market spread.

All three training seeds share the fold assignment. For paired intervals we resample whole `time_id` windows within each validation fold 2,000 times. Models and seeds receive the same draws, and squared relative errors are pooled using the actual row counts. Intervals describe window-sampling variation conditional on these fitted models. The variants share the same cross-validation evaluation. An independent forward test requires reliable timestamps. [Seed and regime scores](results/comparison/metrics.csv) · [Paired intervals and stock wins](results/comparison/paired.csv) · [Fold scores](results/comparison/folds.csv)

Grouping by the market state available at forecast time gives relative market-GRU gains of 2.43%, 2.80% and 6.45% in low, middle and high windows. The state is the median current-window realized volatility across stocks, classified using tertiles of training windows in each fold. [Observable market states](results/comparison/market-states.csv)

### How much does minute order matter?

We trained one CNN on the ten minutes in their observed order. For the comparison, we independently permuted each sample’s ten steps and trained a second CNN with the same architecture. The six features within each minute stay together. Both versions use the same validation windows and training seeds.

![Matched validation gains across folds and training seeds, and the distribution of gains across 112 stocks.](results/minute-order.png)

**The ordered CNN won all nine matched fold–seed comparisons.** Each point on the left is one comparison. Relative reductions in RMSPE range from 1.31% to 2.42%. The three seeds share the same fold assignment.

**The median stock saw a 2.16% reduction.** Each point on the right represents one stock. Stock 14 gained the most (6.25%). Error increased for stocks 31 and 110, by 2.78% and 0.11% respectively. For each stock we compute out-of-fold RMSPE for each seed, average the three scores for each model, then calculate the reduction relative to shuffling. The headline 1.85% pools all observations before comparing models. [Per-stock results](results/minute-order-by-stock.csv)

<a id="en-scores"></a>

### Scores for the seven original methods

Lower RMSPE is better. Each seed column pools out-of-fold predictions across three folds. **Only 0.000085 separates GRU and LSTM** on the mean. LSTM wins seeds 42 and 44, while GRU’s larger lead on seed 43 puts it first on average.

| Method | Seed 42 | Seed 43 | Seed 44 | Mean RMSPE |
|---|---:|---:|---:|---:|
| GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| LSTM | 0.236892 | 0.236609 | 0.236467 | 0.236656 |
| CNN | 0.239173 | 0.238077 | 0.238230 | 0.238493 |
| LightGBM | 0.240418 | 0.240418 | 0.240418 | 0.240418 |
| MLP | 0.242533 | 0.242020 | 0.243207 | 0.242587 |
| Shuffled CNN | 0.243410 | 0.242533 | 0.243020 | 0.242988 |
| Persistence | 0.341354 | 0.341354 | 0.341354 | 0.341354 |

Splitting validation targets at the training fold’s volatility tertiles gives GRU the lowest mean error in the low and high regimes. LightGBM narrowly leads LSTM in the middle (0.213092 versus 0.213187). The chart shows each model’s error reduction against persistence within that regime. [Source metrics](results/summary.csv)

![Reduction in RMSPE versus persistence in the low, middle and high volatility regimes.](results/volatility-regimes.png)

### Experiment design

#### Data and models

Each observation is identified by `(stock_id, time_id)`. Each stock’s order book and trade records yield **ten one-minute steps with six features per step**. Features are realized volatility of the top-of-book weighted average price (WAP), mean relative spread, mean depth imbalance, quote update count, traded volume and trade order count. The last three use `log1p`. Missing book or trade minutes contribute zeros for their respective features. A quote-to-quote return crossing a minute boundary belongs to the later quote’s minute. [Feature construction](prepare.py) · [Competition data](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data)

| Method | Use of the observation window |
|---|---|
| Persistence | Predicts the next window’s volatility with the square root of the sum of the ten squared minute volatilities. |
| LightGBM and MLP | Flatten the ordered inputs into 60 columns. LightGBM weights samples inversely to the squared target. The MLP uses a 32-unit hidden layer. |
| CNN | Two one-dimensional convolutional layers with kernel width three capture local patterns. The final readout retains position. |
| GRU and LSTM | Read the ten steps sequentially and predict from the final 32-dimensional hidden state. |
| Shuffled CNN | Independently permutes the ten steps in each sample, keeping all six features of each minute together. The same CNN is retrained and evaluated on permuted inputs. |

#### Validation and interpretation

- **Grouping.** Three folds are split by `time_id`. All stocks sharing a window stay together. The validation folds contain 1,277, 1,277 and 1,276 distinct windows. The organizer randomized time IDs, so these folds measure performance on unseen windows. A forward-in-time evaluation would require reliable timestamps. [Organizer’s data FAQ](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/249752)
- **Scoring.** RMSPE is `sqrt(mean(((prediction - target) / target)²))`. A given absolute error weighs more when realized volatility is low. Low, middle and high regimes use tertile cutoffs fitted to each training fold and applied to observed validation targets.
- **Training.** The split, minute permutations and LightGBM use seed 42 throughout. Neural training seeds 42, 43 and 44 vary initialization and minibatch order. Channel means, standard deviations and the target median are fitted within each training fold. Neural nets use a Softplus output, squared relative error and Adam at 0.001 for eight epochs with batches of 512. LightGBM uses 200 boosting rounds at a learning rate of 0.05. [Training code](train.py)
- **Scope.** The three seeds quantify training variability on one fixed fold assignment. Shuffling changes both minute position and neighboring relationships, so the ablation estimates the combined benefit of keeping the original order. All scores are out-of-fold estimates on the competition training data.

<a id="en-reproduce"></a>

### Reproduce locally

Extract the data to `data/optiver-kaggle/` with `train.csv`, `book_train.parquet/` and `trade_train.parquet/` directly underneath. Preserve the per-stock partitions. This experiment used the Kaggle community copy. [Competition](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data) · [Data used](https://www.kaggle.com/datasets/akshaymairal/optiver-realized-volatility)

Run PowerShell from the repository root. The experiment used Windows, Python 3.12.14, PyTorch 2.10.0+cu128 and a GeForce RTX 5060 Laptop GPU (driver 573.01). Neural networks train on CUDA. Feature extraction and LightGBM run on CPU. With features prepared, training and exporting the seven baseline methods across all three runs took 15 minutes 22 seconds. [Dependencies](requirements.txt) · [PyTorch builds](https://pytorch.org/get-started/previous-versions/)

```powershell
uv venv --python 3.12 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r requirements.txt
uv pip install --python $py 'torch==2.10.0+cu128' --index-url https://download.pytorch.org/whl/cu128
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```

```powershell
& $py prepare.py --data data/optiver-kaggle --output features.npz
if ($LASTEXITCODE -ne 0) { throw 'Feature preparation failed' }
foreach ($seed in 42, 43, 44) {
    & $py train.py --features features.npz --output "results/seed-$seed" --device cuda --folds 3 --epochs 8 --seed 42 --training-seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
& $py summarize.py
if ($LASTEXITCODE -ne 0) { throw 'Metric summary failed' }
& $py exhibit.py
```

After the baseline runs, run the extensions, alternative partition and paired comparisons below.

```powershell
$runs = [ordered]@{
    extensions = @('market_gru', 'tcn', 'attention')
    ablations = @('market_tcn', 'market_attention', 'ratio_gru', 'market_ratio_gru', 'market_stock_gru', 'market_rv_gru')
    identity = @('stock_gru', 'market_stock_gru_swa')
}
foreach ($seed in 42, 43, 44) {
    foreach ($run in $runs.GetEnumerator()) {
        $models = $run.Value
        & $py train.py --features features.npz --output "results/$($run.Key)/seed-$seed" --models @models --device cuda --folds 3 --epochs 8 --seed 42 --training-seed $seed
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $($run.Key), seed $seed" }
    }
}
& $py train.py --features features.npz --output results/resplit --models gru market_gru market_stock_gru_swa --device cuda --folds 3 --epochs 8 --seed 314159 --training-seed 42
if ($LASTEXITCODE -ne 0) { throw 'Split sensitivity run failed' }
& $py train.py --features features.npz --output results/resplit-winner --models market_stock_gru --device cuda --folds 3 --epochs 8 --seed 314159 --training-seed 42
if ($LASTEXITCODE -ne 0) { throw 'Top model sensitivity run failed' }
& $py compare_models.py
```

`summarize.py` writes aggregate metrics and the regime chart. `exhibit.py` reads the order book and each run’s locally generated `predictions.csv` to rebuild the window example, minute-order figure and per-stock table. [Fold scores for seed 42](results/seed-42/fold_metrics.csv) · [Seed 43](results/seed-43/fold_metrics.csv) · [Seed 44](results/seed-44/fold_metrics.csv)
