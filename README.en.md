# Forecasting the next ten minutes of realized volatility

[中文](README.md) · [Model scores](#scores) · [Reproduce](#reproduce)

Does it help to keep ten one-minute summaries of quotes and trades in sequence? Across **112 stocks and 428,932 labeled observations** from the Optiver competition, preserving minute order reduced the CNN’s pooled RMSPE by **1.85%**. The ordered model also had lower error on **110 of 112 stocks** when scored individually.

![An observed order-book window and the GRU forecast for the following ten minutes.](results/forecast-window.png)

This is the first entry in the training label file. The line traces the best-level weighted price of stock 0 in window 5, in basis points relative to its first quote. The model also saw spread, depth imbalance and trades over those ten minutes. Trained on other windows, the GRU forecast **0.389%** realized volatility for the next ten minutes. The observed value was **0.414%**. The comparisons below use all labeled observations. [Figure code](exhibit.py)

## How much does minute order matter?

We trained one CNN on the ten minutes in their observed order. For the comparison, we independently permuted each sample’s ten steps and trained a second CNN with the same architecture. The six features within each minute stay together. Both versions use the same validation windows and training seeds.

![Matched validation gains across folds and training seeds, and the distribution of gains across 112 stocks.](results/minute-order.png)

**The ordered CNN won all nine matched fold–seed comparisons.** Each point on the left is one comparison. Relative reductions in RMSPE range from 1.31% to 2.42%. The three seeds share the same fold assignment.

**The median stock saw a 2.16% reduction.** Each point on the right represents one stock. Stock 14 gained the most (6.25%). Error increased for stocks 31 and 110, by 2.78% and 0.11% respectively. For each stock we compute out-of-fold RMSPE for each seed, average the three scores for each model, then calculate the reduction relative to shuffling. The headline 1.85% pools all observations before comparing models. [Per-stock results](results/minute-order-by-stock.csv)

<a id="scores"></a>

## Model scores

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

## Experiment design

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

## Reproduce locally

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
