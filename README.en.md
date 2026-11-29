# Forecasting the next ten minutes of realized volatility

[中文](README.md#中文) · [Model scores](#scores) · [Reproduce](#reproduce)

Does it help to keep ten one-minute summaries of quotes and trades in sequence? Across **112 stocks and 428,932 labeled observations** from the Optiver competition, preserving minute order reduced the CNN’s pooled RMSPE by **1.85%**. The ordered model also had lower error on **110 of 112 stocks** when scored individually. Across 19 methods, the best mean RMSPE is 0.224130 from the Market + stock-embedding GRU, a 5.26% reduction from the original GRU. [Model optimization](#optimization-en)

![An observed order-book window and the GRU forecast for the following ten minutes.](results/forecast-window.png)

This is the first entry in the training label file. The line traces the best-level weighted price of stock 0 in window 5, in basis points relative to its first quote. The model also saw spread, depth imbalance and trades over those ten minutes. Trained on other windows, the GRU forecast **0.389%** realized volatility for the next ten minutes. The observed value was **0.414%**. The comparisons below use all labeled observations. [Figure code](exhibit.py)

<a id="optimization-en"></a>

## Architecture or market context?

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

## How much does minute order matter?

We trained one CNN on the ten minutes in their observed order. For the comparison, we independently permuted each sample’s ten steps and trained a second CNN with the same architecture. The six features within each minute stay together. Both versions use the same validation windows and training seeds.

![Matched validation gains across folds and training seeds, and the distribution of gains across 112 stocks.](results/minute-order.png)

**The ordered CNN won all nine matched fold–seed comparisons.** Each point on the left is one comparison. Relative reductions in RMSPE range from 1.31% to 2.42%. The three seeds share the same fold assignment.

**The median stock saw a 2.16% reduction.** Each point on the right represents one stock. Stock 14 gained the most (6.25%). Error increased for stocks 31 and 110, by 2.78% and 0.11% respectively. For each stock we compute out-of-fold RMSPE for each seed, average the three scores for each model, then calculate the reduction relative to shuffling. The headline 1.85% pools all observations before comparing models. [Per-stock results](results/minute-order-by-stock.csv)

<a id="scores"></a>

## Scores for the seven original methods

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
