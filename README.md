# Optiver 订单簿波动率预测 | Realized Volatility Forecasting with Optiver Order Books

[中文](#中文) · [English](#english) · [复现实验 / Reproduce](#reproduce) · [结果数据 / Results](results/summary.csv)

## 中文

### 研究问题

观察一只股票 10 分钟的报价和成交，能把**接下来 10 分钟的已实现波动率**预测到什么程度？如果模型看得到完整的十个一分钟片段，保留先后顺序还能带来多少改善？本项目用相同的输入比较两种基线、四种神经网络，并用打乱分钟顺序的 CNN 做对照。

### 全量实验结果

全部 **112 只股票、3,830 个时间窗口、428,932 条带标签样本**进入三折交叉验证。表中每个分数由一轮训练的全部折外预测计算。最后一列是三个训练种子得分的算术平均，按该列升序排名。RMSPE 越低越好。[各波动区间的完整结果](results/summary.csv)

| 方法 | 种子 42 | 种子 43 | 种子 44 | 平均 RMSPE |
|---|---:|---:|---:|---:|
| GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| LSTM | 0.236892 | 0.236609 | 0.236467 | 0.236656 |
| CNN | 0.239173 | 0.238077 | 0.238230 | 0.238493 |
| LightGBM | 0.240418 | 0.240418 | 0.240418 | 0.240418 |
| MLP | 0.242533 | 0.242020 | 0.243207 | 0.242587 |
| 打乱顺序的 CNN | 0.243410 | 0.242533 | 0.243020 | 0.242988 |
| 当前窗口波动率 | 0.341354 | 0.341354 | 0.341354 | 0.341354 |

**GRU 与 LSTM 接近。** GRU 的平均 RMSPE 为 0.236571，仅比 LSTM 低 0.000085。按单次运行看，LSTM 赢了种子 42 和 44，GRU 在种子 43 的优势足以改变平均排名。按波动区间看，GRU 的平均误差在低、高波动组最低，LightGBM 在中波动组略优于 LSTM（0.213092 对 0.213187）。

**分钟顺序的影响更一致。** 在三个种子、每种子三折的全部九次配对中，正常顺序的 CNN 都优于打乱顺序的 CNN。保留顺序使跨种子平均 RMSPE 从 0.242988 降到 0.238493，相对降幅为 **1.85%**。

![各波动区间与当前窗口基线相比的 RMSPE 降幅](results/volatility-regimes.png)

图中每格为 `1 − 模型平均 RMSPE / 同组基线 RMSPE`，数值越大，模型在该组相对基线的改善越大。

### 数据与模型

每条样本由 `(stock_id, time_id)` 唯一标识。预处理按股票读取盘口和成交 Parquet，把观察窗压缩为 **10 个一分钟片段 × 6 个特征**。每分钟计算一档盘口加权价格（WAP）的已实现波动率、平均相对买卖价差、平均盘口量不平衡、报价更新次数、成交量和成交订单数。后三项取 `log1p`。无更新的分钟相应特征填零。跨分钟的连续报价收益计入后一个报价所在分钟。[特征实现](prepare.py) · [Optiver 赛事数据](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data)

| 方法 | 如何使用这十分钟 |
|---|---|
| 当前窗口波动率 | 对十个分钟波动率取平方和的平方根，直接预测下一窗口。 |
| LightGBM、MLP | 将特征按顺序摊平为 60 列。LightGBM 用与目标平方成反比的样本权重，MLP 用 32 个隐藏单元。 |
| CNN | 两层核宽为 3 的一维卷积提取相邻分钟模式，保留位置后输出一个波动率预测。 |
| GRU、LSTM | 按顺序读取十个片段，将最后一分钟的 32 维隐藏状态映射为预测。 |
| 打乱顺序的 CNN | 在每条样本内部独立排列十个片段，保留每分钟的六个特征，以相同 CNN 配置重新训练并验证。 |

### 验证设计与解读

- **拆分单位是时间窗口。** 按 `time_id` 固定分成三折，同一窗口的全部股票在同一折。三个验证折各含 1,277、1,277、1,276 个窗口。赛事打乱了时间编号，因此这些分数衡量模型对未见窗口的泛化能力；检验按真实日期向前预测还需要可靠时间戳。[主办方数据说明](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/249752)
- **指标按样本计算。** RMSPE 是各样本相对误差平方的均值再开平方，即 `sqrt(mean(((prediction - target) / target)²))`。相同大小的绝对误差对低波动样本影响更大。低、中、高波动组的阈值取自每折训练标签的三分位数，汇总时按验证样本的真实波动率归组。
- **训练与比较。** 折划分、分钟置乱和 LightGBM 种子固定为 42。神经网络训练种子为 42、43、44，改变初始化和批次顺序。每折仅用训练数据估计各通道均值、标准差及目标中位数。网络使用 Softplus 输出和相对平方误差，Adam 学习率 0.001，批量 512，训练 8 轮。LightGBM 用 200 轮、学习率 0.05。[训练实现](train.py)
- **结论范围。** 三个种子共用同一组验证样本，刻画这一折划分下的训练波动。CNN 对照同时改变分钟的位置和相邻关系，因此它衡量保留完整分钟顺序的收益。这里报告的是竞赛训练集的折外成绩。

## English

### Research question

How well do ten minutes of quotes and trades predict a stock’s realized volatility over the **next ten minutes**? Does a model benefit from knowing when each minute occurred within the input window? The experiment compares two baselines and four neural architectures on the same features. A separately trained CNN receives the same observations in shuffled order.

### Full-sample results

The experiment covers **112 stocks, 3,830 windows and 428,932 labeled observations**. Each seed column reports RMSPE pooled over all out-of-fold predictions from three folds. The last column is the arithmetic mean of the three seed scores. Lower is better. [Scores by volatility regime](results/summary.csv)

| Method | Seed 42 | Seed 43 | Seed 44 | Mean RMSPE |
|---|---:|---:|---:|---:|
| GRU | 0.237344 | 0.235883 | 0.236487 | 0.236571 |
| LSTM | 0.236892 | 0.236609 | 0.236467 | 0.236656 |
| CNN | 0.239173 | 0.238077 | 0.238230 | 0.238493 |
| LightGBM | 0.240418 | 0.240418 | 0.240418 | 0.240418 |
| MLP | 0.242533 | 0.242020 | 0.243207 | 0.242587 |
| Shuffled CNN | 0.243410 | 0.242533 | 0.243020 | 0.242988 |
| Persistence | 0.341354 | 0.341354 | 0.341354 | 0.341354 |

**GRU and LSTM are close.** GRU leads on mean RMSPE at 0.236571, just 0.000085 below LSTM. LSTM wins seeds 42 and 44, while GRU's larger lead on seed 43 puts it first on the average. GRU has the lowest mean error in the low- and high-volatility groups. LightGBM narrowly leads LSTM in the middle group (0.213092 versus 0.213187).

**Minute order has a more consistent effect.** The ordered CNN beats its shuffled counterpart in all nine matched fold–seed comparisons. Preserving order reduces mean RMSPE from 0.242988 to 0.238493, a **1.85%** relative reduction.

![RMSPE reduction from persistence by volatility regime](results/volatility-regimes.png)

Each cell is `1 − mean model RMSPE / baseline RMSPE` within the same regime. Larger values indicate a greater reduction in error.

### Data and models

Each observation is identified by `(stock_id, time_id)`. Each stock’s order book and trade records yield **ten one-minute steps with six features per step**. Features are realized volatility of the top-of-book weighted average price (WAP), mean relative spread, mean depth imbalance, quote update count, traded volume and trade order count. The last three use `log1p`. Missing book or trade minutes contribute zeros for their respective features. A quote-to-quote return crossing a minute boundary belongs to the later quote’s minute. [Feature construction](prepare.py) · [Competition data](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data)

| Method | Use of the observation window |
|---|---|
| Persistence | Predicts the next window’s volatility with the square root of the sum of the ten squared minute volatilities. |
| LightGBM and MLP | Flatten the ordered inputs into 60 columns. LightGBM weights samples inversely to the squared target. The MLP uses a 32-unit hidden layer. |
| CNN | Two one-dimensional convolutional layers with kernel width three capture local patterns. The final readout retains position. |
| GRU and LSTM | Read the ten steps sequentially and predict from the final 32-dimensional hidden state. |
| Shuffled CNN | Independently permutes the ten steps in each sample, keeping all six features of each minute together. The same CNN is retrained and evaluated on permuted inputs. |

### Validation and interpretation

- **Grouping.** Three folds are split by `time_id`. All stocks sharing a window stay together. The validation folds contain 1,277, 1,277 and 1,276 distinct windows. The organizer randomized time IDs, so these folds measure performance on unseen windows. A forward-in-time evaluation would require reliable timestamps. [Organizer’s data FAQ](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/249752)
- **Scoring.** RMSPE is `sqrt(mean(((prediction - target) / target)²))`. A given absolute error weighs more when realized volatility is low. Low, middle and high regimes use tertile cutoffs fitted to each training fold and applied to observed validation targets.
- **Training.** The split, minute permutations and LightGBM use seed 42 throughout. Neural training seeds 42, 43 and 44 vary initialization and minibatch order. Channel means, standard deviations and the target median are fitted within each training fold. Neural nets use a Softplus output, squared relative error and Adam at 0.001 for eight epochs with batches of 512. LightGBM uses 200 boosting rounds at a learning rate of 0.05. [Training code](train.py)
- **Scope.** The three seeds quantify training variability on one fixed fold assignment. Shuffling changes both minute position and neighboring relationships, so the ablation estimates the combined benefit of keeping the original order. All scores are out-of-fold estimates on the competition training data.

<a id="reproduce"></a>

## 复现实验 / Reproduce the experiment

**数据 / Data.** 下载并解压到 `data/optiver-kaggle/`，保留 `stock_id=…` 分区。该目录应直接包含 `train.csv`、`book_train.parquet/` 和 `trade_train.parquet/`。本次运行使用 Kaggle 上的社区副本。Download and extract the competition files into that directory, preserving stock partitions. This run used the Kaggle community copy. [赛事 / Competition](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data) · [使用的副本 / Data used](https://www.kaggle.com/datasets/akshaymairal/optiver-realized-volatility)

**环境 / Environment.** Windows, Python 3.12.14, NVIDIA GeForce RTX 5060 Laptop GPU, NVIDIA driver 573.01, PyTorch 2.10.0+cu128. 神经网络使用 CUDA，特征计算和 LightGBM 使用 CPU。Neural models train on CUDA. Preprocessing and LightGBM run on CPU. [依赖版本 / Package versions](requirements.txt) · [官方 PyTorch 安装矩阵 / Official PyTorch builds](https://pytorch.org/get-started/previous-versions/)

复用全量特征时，七组模型的三折运行用时分别为 5 分 23 秒、4 分 57 秒和 5 分 02 秒。With features prepared, the three full runs took 5:23, 4:57 and 5:02 on this laptop.

在仓库根目录运行以下 PowerShell 命令。Run these commands in PowerShell at the repository root.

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
```

**结果文件 / Output files**

| 文件 / File | 内容 / Contents |
|---|---|
| [summary.csv](results/summary.csv) | 七种方法在三个种子的总体与分组 RMSPE，以及跨种子均值。Overall and regime scores per seed and their mean. |
| [Seed 42](results/seed-42/) · [Seed 43](results/seed-43/) · [Seed 44](results/seed-44/) | 每次运行的 `metrics.csv` 和 `fold_metrics.csv`。Pooled, regime and per-fold metrics for each run. |
| `results/seed-*/predictions.csv` | 由训练命令在本地生成，逐行保存股票、窗口、折号、标签、波动分组及七组折外预测。Generated locally with one row per stock-window, including the fold, target, regime and all seven predictions. |
