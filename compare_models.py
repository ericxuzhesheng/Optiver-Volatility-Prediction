"""Compare the original models and optimized variants on matched out-of-fold predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

SEEDS = (42, 43, 44)
LABELS = ["target", "fold", "volatility_group"]
PAIRS = [
    ("gru", "tcn"), ("gru", "attention"),
    ("gru", "market_gru"), ("tcn", "market_tcn"), ("attention", "market_attention"),
    ("gru", "ratio_gru"), ("market_gru", "market_ratio_gru"), ("ratio_gru", "market_ratio_gru"),
    ("market_gru", "market_blend"), ("market_gru", "market_stock_gru"), ("gru", "market_stock_gru"),
    ("gru", "market_rv_gru"), ("market_rv_gru", "market_gru"),
    ("gru", "stock_gru"), ("stock_gru", "market_stock_gru"),
    ("market_stock_gru", "market_stock_gru_swa"), ("gru", "market_stock_gru_swa"),
    ("gru", "market_blend"),
]


def read_seed(root, seed):
    """Align experiment batches by stock and time, never by row position."""
    def read(directory):
        frame = pd.read_csv(directory / f"seed-{seed}" / "predictions.csv")
        frame = frame.set_index(["stock_id", "time_id"]).sort_index()
        if not frame.index.is_unique:
            raise ValueError(f"Duplicate stock and window keys in {directory}, seed {seed}")
        return frame

    reference = read(root)
    frames = [reference]
    for directory in ("extensions", "ablations", "identity"):
        frame = read(root / directory)
        if not frame[LABELS].equals(reference[LABELS]):
            raise ValueError(f"Labels, folds or coverage differ in {directory}, seed {seed}")
        frames.append(frame.drop(columns=LABELS))
    pred = pd.concat(frames, axis=1, verify_integrity=True)
    pred["market_blend"] = pred[["market_gru", "market_tcn", "market_attention"]].mean(axis=1, skipna=False)
    return pred


def bootstrap_scores(window_losses, window_meta, draws=2000):
    """Resample whole windows within folds, sharing draws across models and seeds."""
    rng = np.random.default_rng(42)
    losses = np.stack(window_losses, axis=1)
    scores = []
    for start in range(0, draws, 50):
        block = min(50, draws - start)
        sums = np.zeros((block, *losses.shape[1:]))
        counts = np.zeros(block)
        for _, sub in window_meta.groupby("fold"):
            pos = window_meta.index.get_indexer(sub.index)
            weights = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), size=block)
            sums += (weights @ losses[pos].reshape(len(pos), -1)).reshape(sums.shape)
            counts += weights @ sub["rows"].to_numpy()
        scores.append(np.sqrt(sums / counts[:, None, None]).mean(axis=1))
    return np.concatenate(scores)


def observed_market_state(pred):
    """Classify windows using their median current RV and fold-local training cutoffs."""
    windows = pred.groupby(level="time_id").agg(rv=("persistence", "median"), fold=("fold", "first"))
    state = pd.Series(index=windows.index, dtype="str", name="market_state")
    for fold in windows.fold.unique():
        held_out = windows.fold.eq(fold)
        low, high = windows.rv[~held_out].quantile([1 / 3, 2 / 3])
        rv = windows.rv[held_out]
        state.loc[held_out] = np.select([rv <= low, rv <= high], ["low", "middle"], default="high")
    return state.reindex(pred.index.get_level_values("time_id")).to_numpy()


def plot_context(overall, output):
    fig = Figure(figsize=(8.8, 4.2), layout="constrained")
    ax = fig.subplots()
    stock = ["gru", "tcn", "attention", "ratio_gru", "stock_gru"]
    market = ["market_" + name for name in stock]
    left = overall.loc[market, "mean_rmspe"].to_numpy()
    right = overall.loc[stock, "mean_rmspe"].to_numpy()
    y = np.arange(len(stock))
    ax.hlines(y, np.minimum(left, right), np.maximum(left, right), color="#b7c9cc", lw=3)
    ax.scatter(right, y, color="#58677c", s=55, label="Stock only", zorder=3)
    ax.scatter(left, y, color="#007b71", s=55, label="Stock + market", zorder=3)
    for row, (a, b) in enumerate(zip(left, right)):
        for x, other, color in [(a, b, "#00736a"), (b, a, "#435068")]:
            shift = -8 if x < other else 8
            ax.annotate(f"{x:.4f}", (x, row), xytext=(shift, 0), textcoords="offset points",
                        ha="right" if shift < 0 else "left", va="center", color=color)
    ax.margins(x=.25, y=.22)
    ax.invert_yaxis()
    ax.set_yticks(y, ["GRU", "Dilated TCN", "Self-attention", "Ratio-target GRU", "Stock-embedding GRU"])
    ax.set_xlabel("Mean out-of-fold RMSPE across three training seeds   ·   Lower is better")
    ax.set_title("What do two market-wide features add?", loc="left", fontsize=19, weight="bold", pad=18)
    ax.grid(axis="x", color="#e0e7ea", lw=.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, frameon=False)
    fig.savefig(output, dpi=160)


def main():
    root = Path("results")
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    metrics, folds, stock_scores, state_scores, window_losses = [], [], [], [], []
    reference = None
    for seed in SEEDS:
        pred = read_seed(root, seed)
        metadata = pred[LABELS]
        if reference is None:
            reference = metadata
            state = observed_market_state(pred)
        elif not reference.equals(metadata):
            raise ValueError("Sample keys, labels or fold assignments differ across seeds")
        values = pred.drop(columns=LABELS)
        if seed == SEEDS[0]:
            model_order = values.columns
        else:
            if set(values.columns) != set(model_order):
                raise ValueError("Model coverage differs across seeds")
            values = values[model_order]
        if not np.isfinite(values).all().all() or (values < 0).any().any():
            raise ValueError(f"Invalid volatility predictions for seed {seed}")
        if not np.isfinite(pred.target).all() or not (pred.target > 0).all():
            raise ValueError(f"Invalid predictions or targets for seed {seed}")
        squared = values.div(pred.target, axis=0).sub(1).pow(2)
        regimes = np.sqrt(squared.groupby(pred.volatility_group).mean())
        regimes.loc["all"] = np.sqrt(squared.mean())
        metrics.append(regimes)
        folds.append(np.sqrt(squared.groupby(pred.fold).mean()))
        stock_scores.append(np.sqrt(squared.groupby(level="stock_id").mean()))
        state_scores.append(np.sqrt(squared.groupby(state).mean()))
        window_losses.append(squared.groupby(level="time_id").sum().to_numpy())

    by_seed = pd.concat(metrics, keys=SEEDS, names=["seed", "group"]).rename_axis(columns="model")
    summary = by_seed.stack().unstack("seed").add_prefix("seed_")
    summary["mean_rmspe"] = summary.mean(axis=1)
    summary = summary.reset_index().sort_values(["group", "mean_rmspe"])
    summary.to_csv(out / "metrics.csv", index=False)
    fold_scores = pd.concat(folds, keys=SEEDS, names=["seed", "fold"])
    fold_scores.to_csv(out / "folds.csv")

    windows = reference.groupby(level="time_id").fold
    if windows.nunique().max() != 1:
        raise ValueError("A time window spans multiple folds")
    meta = windows.agg(fold="first", rows="size")
    draws = pd.DataFrame(bootstrap_scores(window_losses, meta), columns=fold_scores.columns)
    overall = summary.query("group == 'all'").set_index("model")
    by_stock = pd.concat(stock_scores).groupby(level="stock_id").mean()
    by_stock.to_csv(out / "by-stock.csv")
    by_state = pd.concat(state_scores).groupby(level=0).mean()
    by_state.index.name = "observed_market_state"
    by_state.insert(0, "rows", pd.Series(state).value_counts())
    by_state.to_csv(out / "market-states.csv")
    pairs = []
    for base, candidate in PAIRS:
        gain = 100 * (1 - overall.loc[candidate, "mean_rmspe"] / overall.loc[base, "mean_rmspe"])
        lo, hi = (100 * (1 - draws[candidate] / draws[base])).quantile([.025, .975])
        wins = (fold_scores[candidate] < fold_scores[base]).sum()
        stock_wins = (by_stock[candidate] < by_stock[base]).sum()
        pairs.append((base, candidate, gain, lo, hi, wins, stock_wins))
    pd.DataFrame(pairs, columns=["reference", "candidate", "gain_pct", "ci_low_pct", "ci_high_pct",
                                 "wins_of_nine", "stock_wins"]).to_csv(out / "paired.csv", index=False)
    plot_context(overall, out / "market-context.png")
    print(overall.to_string())


if __name__ == "__main__":
    main()
