"""Turn Optiver's partitioned Parquet files into ten-minute feature tensors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["time_id", "minute"]
BOOK_COLUMNS = [
    "time_id", "seconds_in_bucket", "bid_price1", "ask_price1", "bid_size1", "ask_size1",
]
TRADE_COLUMNS = ["time_id", "seconds_in_bucket", "size", "order_count"]
FEATURES = [
    "wap_rv", "relative_spread", "size_imbalance", "log_book_updates",
    "log_trade_volume", "log_trade_orders",
]


def read_events(path, columns):
    events = pd.read_parquet(path, columns=columns)
    if events.isna().any().any():
        raise ValueError(f"Unexpected missing values in {path}")
    seconds = events["seconds_in_bucket"]
    if not seconds.between(0, 599).all():
        raise ValueError(f"Expected seconds in [0, 599] in {path}")
    return events.assign(minute=(seconds // 60).astype("int8"))


def stock_features(data_dir, stock_id, time_ids):
    book = read_events(data_dir / "book_train.parquet" / f"stock_id={stock_id}", BOOK_COLUMNS)
    book = book[book.time_id.isin(time_ids)].sort_values(["time_id", "seconds_in_bucket"])
    if book.time_id.nunique() != len(time_ids):
        raise ValueError(f"Some labels for stock_id={stock_id} have no matching book window")

    total_size = book.bid_size1 + book.ask_size1
    mid = (book.bid_price1 + book.ask_price1) / 2
    wap = (book.bid_price1 * book.ask_size1 + book.ask_price1 * book.bid_size1) / total_size
    if not (np.isfinite(wap) & (wap > 0) & np.isfinite(mid) & (mid > 0)).all():
        raise ValueError(f"Invalid best-level book quotes for stock_id={stock_id}")

    book["log_wap"] = np.log(wap)
    # The first update has no preceding observation inside the window.
    book["squared_return"] = book.groupby("time_id").log_wap.diff().pow(2)
    book["relative_spread"] = (book.ask_price1 - book.bid_price1) / mid
    book["size_imbalance"] = (book.bid_size1 - book.ask_size1) / total_size
    book_minutes = book.groupby(KEYS).agg(
        squared_return=("squared_return", "sum"),
        relative_spread=("relative_spread", "mean"),
        size_imbalance=("size_imbalance", "mean"),
        log_book_updates=("time_id", "size"),
    )
    trade = read_events(data_dir / "trade_train.parquet" / f"stock_id={stock_id}", TRADE_COLUMNS)
    trade_minutes = trade[trade.time_id.isin(time_ids)].groupby(KEYS).agg(
        log_trade_volume=("size", "sum"), log_trade_orders=("order_count", "sum"),
    )

    minutes = pd.MultiIndex.from_product([time_ids, range(10)], names=KEYS)
    features = book_minutes.join(trade_minutes, how="outer").reindex(minutes, fill_value=0).fillna(0)
    volume_columns = ["log_book_updates", "log_trade_volume", "log_trade_orders"]
    features[volume_columns] = np.log1p(features[volume_columns])
    features["wap_rv"] = np.sqrt(features.pop("squared_return"))
    return features[FEATURES].to_numpy(dtype=np.float32).reshape(len(time_ids), 10, len(FEATURES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Extracted Kaggle data directory")
    parser.add_argument("--output", required=True, type=Path, help="Output .npz file")
    parser.add_argument("--max-stocks", type=int, help="Limit to the first N stock IDs for a quick run")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or (args.max_stocks is not None and args.max_stocks < 1):
        parser.error("Use an .npz output and a positive --max-stocks")

    labels = pd.read_csv(args.data / "train.csv", usecols=["stock_id", "time_id", "target"])
    if labels.empty or labels.isna().any().any() or labels.duplicated(["stock_id", "time_id"]).any():
        raise ValueError("Expected nonempty, unique stock_id/time_id labels with no missing values")
    stock_ids = sorted(labels.stock_id.unique())[:args.max_stocks]
    feature_parts = []
    label_parts = []
    for stock_id in stock_ids:
        stock = labels[labels.stock_id == stock_id]
        feature_parts.append(stock_features(args.data, stock_id, stock.time_id.to_numpy()))
        label_parts.append(stock)
        print(f"stock_id={stock_id}: {len(stock)} windows", flush=True)

    labels = pd.concat(label_parts, ignore_index=True)
    features = np.concatenate(feature_parts)
    targets = labels.target.to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or not (np.isfinite(targets) & (targets > 0)).all():
        raise ValueError("Features must be finite and targets must be finite and positive for RMSPE")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, features=features, feature_names=FEATURES, targets=targets,
        stock_ids=labels.stock_id.to_numpy(), time_ids=labels.time_id.to_numpy(),
    )
    print(f"Saved {features.shape} to {args.output}")


if __name__ == "__main__":
    main()
