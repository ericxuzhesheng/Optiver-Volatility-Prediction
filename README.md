# Optiver 订单簿波动率预测 | Forecasting the Next Ten Minutes of Realized Volatility

[中文](#中文) · [English](#english) · [实验数据 / Results](results/summary.csv)

## 中文

同样的十个一分钟片段，按原顺序交给模型，能比打乱后预测得更准吗？在 Optiver 的 **112 只股票、428,932 个样本**上，保留顺序使 CNN 的总体相对误差指标 RMSPE 降低了 **1.85%**。把股票分开看，112 只中有 **110 只**受益。

![真实盘口示例。十分钟加权价格走势，以及下一窗口的 GRU 预测 0.389% 和实际波动率 0.414%。](results/forecast-window.png)

以训练标签表的第一条记录为例。图左是股票 0 在窗口 5 内的一档加权价格相对首笔报价的变化，单位为基点。模型还看到了同期的盘口深度、价差和成交。用其他窗口训练的 GRU 对接下来十分钟给出 **0.389%** 的波动率预测，事后观测为 **0.414%**。下文的模型成绩覆盖全部样本。[示例图生成代码](exhibit.py)

<a id="minute-order"></a>

### 分钟顺序的作用有多大？

用同样的 CNN 做两次实验：一次按顺序读入十个片段，另一次把每条样本的片段独立打乱后重新训练。每分钟的六个特征始终一起移动，两组使用相同的验证窗口和训练种子。

![左图比较固定三折和三个种子。右图展示按误差降幅排序的 112 只股票，零线以下有两只。](results/minute-order.png)

**九次同折、同种子的比较，按序 CNN 全部胜出。** 左图每个点表示一次配对，误差降幅为 1.31% 至 2.42%。九次比较复用了同一套窗口划分。

**逐只股票看，改善的中位数为 2.16%。** 右图每个点代表一只股票。顺序贡献最大的是股票 14（误差下降 6.25%）。股票 31 和 110 则分别上升 2.78% 和 0.11%。逐股降幅先按股票、种子计算折外 RMSPE，再对三个种子的分数取均值，最后计算相对打乱顺序模型的改善。首页的 1.85% 使用全部样本汇总，两者权重不同。[112 只股票的明细](results/minute-order-by-stock.csv)

<a id="scores"></a>

### 七种方法的成绩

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

在仓库根目录打开 PowerShell。实测环境为 Windows、Python 3.12.14、PyTorch 2.10.0+cu128 和 RTX 5060 Laptop GPU（驱动 573.01）。神经网络使用 CUDA，特征计算和 LightGBM 使用 CPU。特征准备好后，三个种子的训练和导出合计约 15 分 22 秒。[依赖版本](requirements.txt) · [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)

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

`summarize.py` 汇总指标并生成波动分组图。`exhibit.py` 读取原始盘口和各轮本地生成的 `predictions.csv`，重建窗口示例、顺序对照图和逐股明细。[种子 42 的逐折结果](results/seed-42/fold_metrics.csv) · [种子 43](results/seed-43/fold_metrics.csv) · [种子 44](results/seed-44/fold_metrics.csv)

---

## English

Does it help to keep ten one-minute summaries of quotes and trades in sequence? Across **112 stocks and 428,932 labeled observations** from the Optiver competition, preserving minute order reduced the CNN’s pooled RMSPE by **1.85%**. The ordered model also had lower error on **110 of 112 stocks** when scored individually.

![An observed order-book window and the GRU forecast for the following ten minutes.](results/forecast-window.png)

This is the first entry in the training label file. The line traces the best-level weighted price of stock 0 in window 5, in basis points relative to its first quote. The model also saw spread, depth imbalance and trades over those ten minutes. Trained on other windows, the GRU forecast **0.389%** realized volatility for the next ten minutes. The observed value was **0.414%**. The comparisons below use all labeled observations. [Figure code](exhibit.py)

### How much does minute order matter?

We trained one CNN on the ten minutes in their observed order. For the comparison, we independently permuted each sample’s ten steps and trained a second CNN with the same architecture. The six features within each minute stay together. Both versions use the same validation windows and training seeds.

![Matched validation gains across folds and training seeds, and the distribution of gains across 112 stocks.](results/minute-order.png)

**The ordered CNN won all nine matched fold–seed comparisons.** Each point on the left is one comparison. Relative reductions in RMSPE range from 1.31% to 2.42%. The three seeds share the same fold assignment.

**The median stock saw a 2.16% reduction.** Each point on the right represents one stock. Stock 14 gained the most (6.25%). Error increased for stocks 31 and 110, by 2.78% and 0.11% respectively. For each stock we compute out-of-fold RMSPE for each seed, average the three scores for each model, then calculate the reduction relative to shuffling. The headline 1.85% pools all observations before comparing models. [Per-stock results](results/minute-order-by-stock.csv)

<a id="en-scores"></a>

### Model scores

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

Run PowerShell from the repository root. The experiment used Windows, Python 3.12.14, PyTorch 2.10.0+cu128 and a GeForce RTX 5060 Laptop GPU (driver 573.01). Neural networks train on CUDA. Feature extraction and LightGBM run on CPU. With features prepared, training and exporting all three runs took 15 minutes 22 seconds. [Dependencies](requirements.txt) · [PyTorch builds](https://pytorch.org/get-started/previous-versions/)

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

`summarize.py` writes aggregate metrics and the regime chart. `exhibit.py` reads the order book and each run’s locally generated `predictions.csv` to rebuild the window example, minute-order figure and per-stock table. [Fold scores for seed 42](results/seed-42/fold_metrics.csv) · [Seed 43](results/seed-43/fold_metrics.csv) · [Seed 44](results/seed-44/fold_metrics.csv)
