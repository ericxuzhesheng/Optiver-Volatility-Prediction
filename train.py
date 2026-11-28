"""Compare volatility models using the same held-out Optiver time windows."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


MODELS = ("persistence", "lightgbm", "mlp", "cnn", "gru", "lstm", "cnn_shuffled")


class VolatilityNet(nn.Module):
    def __init__(self, model_name, minutes, channels):
        super().__init__()
        self.model_name = model_name
        if model_name == "mlp":
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(minutes * channels, 32), nn.ReLU())
            width = 32
        elif model_name == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, 32, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1), nn.ReLU(), nn.Flatten(),
            )
            width = minutes * 32
        else:
            recurrent = {"gru": nn.GRU, "lstm": nn.LSTM}[model_name]
            self.encoder = recurrent(channels, 32, batch_first=True)
            width = 32
        self.head = nn.Linear(width, 1)

    def forward(self, features):
        if self.model_name == "cnn":
            features = features.transpose(1, 2)
        encoded = self.encoder(features)
        if self.model_name in ("gru", "lstm"):
            sequence, _ = encoded
            encoded = sequence[:, -1, :]
        return F.softplus(self.head(encoded).squeeze(-1))


def train_neural(name, train_x, train_y, valid_x, args, device):
    # Fit the scaler on training windows only and share each channel's scale across minutes.
    center = train_x.mean(axis=(0, 1))
    spread = train_x.std(axis=(0, 1))
    spread[spread == 0] = 1
    y_scale = float(np.median(train_y))
    train_tensor = torch.from_numpy((train_x - center) / spread)
    valid_tensor = torch.from_numpy((valid_x - center) / spread)
    dataset = TensorDataset(train_tensor, torch.from_numpy(train_y / y_scale))
    batches = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    torch.manual_seed(args.training_seed)
    model = VolatilityNet(name, *train_x.shape[1:]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for _ in range(args.epochs):
        for features, targets in batches:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = ((model(features) / targets - 1) ** 2).mean()
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.inference_mode():
        predictions = [model(batch.to(device)).cpu().numpy() for batch in valid_tensor.split(args.batch_size)]
    return np.concatenate(predictions) * y_scale


def train_lightgbm(train_x, train_y, valid_x, args):
    weights = (np.median(train_y) / train_y) ** 2
    dataset = lgb.Dataset(train_x.reshape(len(train_x), -1), label=train_y, weight=weights)
    model = lgb.train(
        {"objective": "regression", "learning_rate": 0.05, "verbosity": -1,
         "num_threads": args.threads, "seed": args.seed},
        dataset, num_boost_round=args.boost_rounds,
    )
    return np.maximum(0, model.predict(valid_x.reshape(len(valid_x), -1)))


def rmspe(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    return float(np.sqrt(np.mean(((predicted - actual) / actual) ** 2)))


def evaluate(data, args, device):
    features, targets = data["features"], data["targets"]
    time_ids = data["time_ids"]
    rv_index = data["feature_names"].tolist().index("wap_rv")
    predictions = pd.DataFrame({"stock_id": data["stock_ids"], "time_id": time_ids, "target": targets})
    fold_scores = []
    splits = GroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    if "cnn_shuffled" in args.models:
        rng = np.random.default_rng(args.seed)
        order = np.argsort(rng.random(features.shape[:2]), axis=1)
        shuffled = np.take_along_axis(features, order[:, :, None], axis=1)

    for fold, (train, valid) in enumerate(splits.split(features, groups=time_ids), start=1):
        train_y, valid_y = targets[train], targets[valid]
        low, high = np.quantile(train_y, [1 / 3, 2 / 3])
        predictions.loc[valid, "fold"] = fold
        predictions.loc[valid, "volatility_group"] = np.select(
            [valid_y <= low, valid_y <= high], ["low", "middle"], default="high",
        )
        for name in args.models:
            if name == "persistence":
                predicted = np.linalg.norm(features[valid, :, rv_index], axis=1)
            elif name == "lightgbm":
                predicted = train_lightgbm(features[train], train_y, features[valid], args)
            elif name == "cnn_shuffled":
                predicted = train_neural("cnn", shuffled[train], train_y, shuffled[valid], args, device)
            else:
                predicted = train_neural(name, features[train], train_y, features[valid], args, device)
            if not np.isfinite(predicted).all():
                raise ValueError(f"{name} produced non-finite predictions in fold {fold}")
            predictions.loc[valid, name] = predicted
            score = rmspe(valid_y, predicted)
            fold_scores.append({"fold": fold, "model": name, "rows": len(valid), "rmspe": score})
            print(f"fold {fold}  {name:16}  RMSPE {score:.6f}", flush=True)

    predictions["fold"] = predictions["fold"].astype(int)
    subsets = [("all", predictions), *predictions.groupby("volatility_group", sort=False)]
    summary = pd.DataFrame([
        {"group": group, "model": name, "rows": len(part), "rmspe": rmspe(part.target, part[name])}
        for group, part in subsets for name in args.models
    ])
    return predictions, pd.DataFrame(fold_scores), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path, help="File written by prepare.py")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--boost-rounds", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, help="Neural initialization and batch order (defaults to --seed)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.training_seed is None:
        args.training_seed = args.seed
    if min(args.epochs, args.batch_size, args.boost_rounds, args.threads) < 1 or args.folds < 2:
        parser.error("Use at least two folds and positive epochs, batch size, boost rounds and threads")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(args.threads)
    with np.load(args.features) as data:
        predictions, folds, summary = evaluate(data, args, torch.device(args.device))
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    folds.to_csv(args.output / "fold_metrics.csv", index=False)
    summary.to_csv(args.output / "metrics.csv", index=False)
    print(summary[summary.group == "all"].sort_values("rmspe").to_string(index=False))


if __name__ == "__main__":
    main()
