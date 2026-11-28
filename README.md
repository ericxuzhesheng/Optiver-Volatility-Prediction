# 用订单簿预测未来 10 分钟的波动率

在本地比较四种深度学习模型。项目读入前 10 分钟的盘口与成交记录，预测 Optiver 给出的下一个 10 分钟窗口的已实现波动率。默认在 CPU 上训练。整个建模和评估流程使用本地文件。

| 方法 | 拿它来比较什么 |
|---|---|
| `persistence` | 将当前窗口的盘口加权价格波动率直接作为预测 |
| `lightgbm` | 把 10 个分钟片段摊平，检验树模型在同样的特征上能做到什么水平 |
| `mlp` | 用同样的摊平特征训练全连接网络 |
| `cnn` | 用一维卷积学习相邻分钟的变化 |
| `gru` | 用 GRU 按分钟更新隐藏状态 |
| `lstm` | 用 LSTM 按分钟更新隐藏状态和记忆单元 |
| `cnn_shuffled` | 在每条样本内独立打乱分钟顺序，用同样的 CNN 配置重新训练并评估 |

## 在 Windows 本地运行

1. 从 [Kaggle 赛事数据页](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/data) 登录下载比赛文件，然后解压到本目录的 `data`。解压后的 `data` 下应直接包含 `train.csv`、`book_train.parquet` 和 `trade_train.parquet`，两个 Parquet 目录都应保留原来的 `stock_id=…` 分区。下载完成后，训练可以离线运行。
2. 在本目录打开 PowerShell。下面的命令使用 `uv` 创建 Python 3.12 环境，先用 5 只股票、2 折和 2 轮训练检查流程。CPU 版 PyTorch 已足够运行这一步。

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'

.\.venv\Scripts\python.exe prepare.py --data data --output features-smoke.npz --max-stocks 5
.\.venv\Scripts\python.exe train.py --features features-smoke.npz --output results-smoke --folds 2 --epochs 2
```

正式比较使用全部股票。要在有 CUDA 的 PyTorch 环境中使用 NVIDIA GPU，可以给训练命令加 `--device cuda`。重复运行时可换一个 `--output` 目录来保留上一次的结果。

```powershell
.\.venv\Scripts\python.exe prepare.py --data data --output features.npz
.\.venv\Scripts\python.exe train.py --features features.npz --output results --folds 3 --epochs 8
```

只比较序列模型时，加 `--models cnn gru lstm cnn_shuffled`。`prepare.py` 按股票读取 Parquet，把每个窗口压缩成 10 个分钟片段。特征包括盘口加权价格波动率、相对买卖价差、盘口量不平衡、报价更新次数、成交量和成交订单数。盘口或成交没有记录的分钟，其对应特征填零。相邻两次报价的对数收益归入后一次报价所在分钟。

## 怎么读结果

- `metrics.csv` 给出整体及低、中、高波动分组的 RMSPE，越低越好。每折的分组阈值由该折训练标签的三分位数确定。
- `fold_metrics.csv` 给出逐折比较。`predictions.csv` 保存每个样本的折号、真实值和各模型的折外预测，便于核查误差。
- 全部模型共用按 `time_id` 分组的折。同一时间窗中的所有股票都在同一折，神经网络的标准化只使用该折训练数据。主办方随机打乱过 `time_id`，所以这里估计的是**未见窗口上的表现**。真实时间上的向前验证需要带可靠时间戳的数据。
- 比较 CNN 与打乱顺序的 CNN，可以检查时间顺序的贡献。比较 LSTM、GRU 与 LightGBM，可以检查序列模型在同一组分钟特征上是否有增益。

[Optiver 官方特征教程](https://www.kaggle.com/code/jiashenliu/introduction-to-financial-concepts-and-data) · [Optiver 数据 FAQ](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/249752) · [PyTorch 本地安装](https://pytorch.org/get-started/locally/)
