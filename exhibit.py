"""Build the README figures from the observed order book and held-out predictions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from prepare import BOOK_COLUMNS

SEEDS = (42, 43, 44)
TEAL = "#007b71"
RUST = "#b74832"
INK = "#172e3d"


def plot_window(data, example, output):
    stock, window = int(example.stock_id), int(example.time_id)
    book = pd.read_parquet(
        data / "book_train.parquet" / f"stock_id={stock}",
        columns=BOOK_COLUMNS, filters=[("time_id", "=", window)],
    )
    book = book.sort_values("seconds_in_bucket")
    wap = (book.bid_price1 * book.ask_size1 + book.ask_price1 * book.bid_size1) / (book.bid_size1 + book.ask_size1)
    observed_rv = np.linalg.norm(np.diff(np.log(wap)))
    if not np.isclose(observed_rv, example.persistence, rtol=2e-4):
        raise ValueError("Book window and persistence prediction disagree")

    fig = Figure(figsize=(10, 4.25), facecolor=INK)
    fig.text(.075, .89, "Ten minutes in the order book", fontsize=24, color="white", weight="bold")
    fig.text(.075, .80, f"Stock {stock}   /   Window {window}   /   Held-out fold {int(example.fold)}   /   Seed 42",
             fontsize=11, color="#bed1da")
    ax = fig.add_axes([.075, .20, .53, .46], facecolor=INK)
    ax.step(book.seconds_in_bucket / 60, (wap / wap.iloc[0] - 1) * 10000,
            where="post", color="#70e0c7", linewidth=1.6)
    ax.set(xlim=(0, 10), xticks=range(0, 11, 2))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_title("Weighted price change (bp)", loc="left", fontsize=11, color="white")
    ax.set_xlabel("Minutes observed", fontsize=10, color="#bed1da")
    ax.grid(axis="y", color="#395261", linewidth=.6)
    ax.tick_params(colors="#bed1da", length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.675, .67, "Next 10 min  /  realized volatility", fontsize=11, color="white")
    for y, label, value, color in [
        (.49, "GRU forecast", example.gru, "#70e0c7"),
        (.27, "Observed target", example.target, "white"),
    ]:
        fig.text(.675, y+.065, label, fontsize=11, color="#bed1da")
        fig.text(.675, y-.045, f"{100*value:.3f}%", fontsize=26, weight="bold", color=color)
    fig.savefig(output, dpi=165)


def plot_order(stock_scores, folds, output):
    gains = stock_scores["gain_pct"].sort_values().to_numpy()
    fold_gains = 100 * (1 - folds.cnn / folds.cnn_shuffled)
    fig = Figure(figsize=(10, 4.6), facecolor="white")
    fig.text(.075, .91, "Where does minute order help?", color=INK, fontsize=23, weight="bold")
    fig.text(.075, .825, "Reduction in RMSPE versus the shuffled CNN  ·  Higher favors the ordered CNN",
             color="#435667", fontsize=11)
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.085, right=.96, bottom=.18, top=.65, wspace=.35)
    for ax, title in [(left, "Same folds, three training seeds"), (right, "One estimate per stock")]:
        ax.set_title(title, loc="left", color=INK, fontsize=13, weight="bold", pad=10)
        ax.grid(axis="y", color="#dbe3e7", linewidth=.75)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor="#384d58")
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.axhline(0, color="#83939b", lw=1)
    for i, (seed, marker) in enumerate(zip(SEEDS, ["o", "s", "^"])):
        scores = fold_gains.loc[seed]
        left.scatter(scores.index + (i-1)*.16, scores, label=str(seed), s=48,
                     marker=marker, color=[TEAL, "#4e6694", "#a16225"][i])
    left.set(xticks=[1, 2, 3], xticklabels=["Fold 1", "Fold 2", "Fold 3"], xlim=(.55, 3.45))
    left.margins(y=.15)
    left.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    left.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(.5,-.13),
                columnspacing=1, handletextpad=.15, fontsize=9)
    right.scatter(np.arange(1, len(gains) + 1), gains, s=15, color=np.where(gains >= 0, TEAL, RUST), linewidths=0)
    right.set(xlabel="Stocks, sorted by error reduction", xlim=(-1, len(gains) + 3))
    right.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    fig.savefig(output, dpi=165)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/optiver-kaggle"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    sample = pd.read_csv(args.data / "train.csv", nrows=1).iloc[0]
    runs, fold_scores = [], []
    for seed in SEEDS:
        run = args.results / f"seed-{seed}"
        cols = ["stock_id", "time_id", "target", "cnn", "cnn_shuffled"]
        if seed == 42:
            cols += ["gru", "fold", "persistence"]
        pred = pd.read_csv(run / "predictions.csv", usecols=cols)
        if seed == 42:
            example = pred.loc[pred.stock_id.eq(sample.stock_id) & pred.time_id.eq(sample.time_id)].squeeze()
            if not np.isclose(example.target, sample.target):
                raise ValueError("Sample target and held-out label disagree")
            plot_window(args.data, example, args.results / "forecast-window.png")
        errors = pred[["cnn", "cnn_shuffled"]].div(pred.target, axis=0).sub(1).pow(2)
        runs.append(np.sqrt(errors.groupby(pred.stock_id).mean()))
        fold_scores.append(pd.read_csv(run / "fold_metrics.csv").pivot(index="fold", columns="model", values="rmspe"))
    stocks = pd.concat(runs, keys=SEEDS, names=["seed", "stock_id"])
    if not stocks.groupby("stock_id").size().eq(len(SEEDS)).all():
        raise ValueError("Stock coverage differs across seeds")
    scores = stocks.groupby("stock_id").mean()
    scores["gain_pct"] = 100 * (1 - scores.cnn / scores.cnn_shuffled)
    scores.to_csv(args.results / "minute-order-by-stock.csv")
    plot_order(scores, pd.concat(fold_scores, keys=SEEDS), args.results / "minute-order.png")


if __name__ == "__main__":
    main()
