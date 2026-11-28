"""Compare full-data RMSPE across neural training seeds on the same folds."""

import argparse
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


def plot_regimes(summary, output):
    scores = summary.pivot(index="model", columns="group", values="mean_rmspe").sort_values("all")
    regimes = scores[["low", "middle", "high"]]
    gains = 100 * (1 - regimes.drop(index="persistence") / regimes.loc["persistence"])
    labels = {"lightgbm": "LightGBM", "cnn_shuffled": "CNN (shuffled)"}
    fig = Figure(figsize=(6.5, 3.8), layout="constrained")
    ax = fig.subplots()
    colors = ax.imshow(gains, cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks(range(3), ["Low volatility", "Middle", "High volatility"])
    ax.set_yticks(range(len(gains)), [labels.get(name, name.upper()) for name in gains.index])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for row, values in enumerate(gains.to_numpy()):
        for col, value in enumerate(values):
            color = "white" if colors.norm(value) > 0.58 else "#162937"
            ax.text(col, row, f"{value:.1f}%", ha="center", va="center", color=color)
    fig.suptitle("RMSPE reduction from the persistence baseline", fontsize=13)
    fig.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = []
    for seed in (42, 43, 44):
        metrics = pd.read_csv(args.results / f"seed-{seed}" / "metrics.csv")
        runs.append(metrics.assign(seed=f"seed_{seed}"))

    scores = pd.concat(runs).pivot(index=["group", "model", "rows"], columns="seed", values="rmspe")
    if scores.isna().any().any():
        raise ValueError("Model names, volatility groups and sample counts must match across runs")
    scores["mean_rmspe"] = scores.mean(axis=1)
    summary = scores.reset_index().sort_values(["group", "mean_rmspe"])
    summary.to_csv(args.results / "summary.csv", index=False)
    plot_regimes(summary, args.results / "volatility-regimes.png")
    print(summary.loc[summary.group == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
