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
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset


MODELS = ("persistence", "lightgbm", "mlp", "cnn", "gru", "lstm", "cnn_shuffled")
EXTENSIONS = ("tcn", "attention", "market_gru", "market_tcn", "market_attention",
              "ratio_gru", "market_ratio_gru", "stock_gru", "market_stock_gru", "market_rv_gru",
              "market_stock_gru_swa")


class TemporalConvNet(nn.Module):
    """Residual causal convolutions with a 15-step receptive field."""

    def __init__(self, channels):
        super().__init__()
        self.input_proj = nn.Conv1d(channels, 32, 1)
        self.layers = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=d) for d in (1, 2, 4))
        self.head = nn.Linear(32, 1)

    def forward(self, features):
        x = self.input_proj(features.transpose(1, 2))
        for layer in self.layers:
            padded = F.pad(x, (2 * layer.dilation[0], 0))
            x = x + F.relu(layer(padded))
        return F.softplus(self.head(x[:, :, -1]).squeeze(-1))


class MinuteAttention(nn.Module):
    def __init__(self, minutes, channels):
        super().__init__()
        self.input_proj = nn.Linear(channels, 32)
        self.position = nn.Parameter(torch.empty(minutes, 32))
        nn.init.normal_(self.position, std=0.02)
        self.block = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True,
        )
        self.head = nn.Linear(32, 1)

    def forward(self, features):
        encoded = self.block(self.input_proj(features) + self.position)
        return F.softplus(self.head(encoded.mean(dim=1)).squeeze(-1))


def market_features(features, feature_names, time_ids):
    """Append contemporaneous cross-stock medians of minute RV and spread."""
    columns = [feature_names.index(name) for name in ("wap_rv", "relative_spread")]
    times, inverse = np.unique(time_ids, return_inverse=True)
    medians = np.empty((len(times), features.shape[1], len(columns)), dtype=features.dtype)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    for i, rows in enumerate(groups):
        medians[i] = np.median(features[rows][:, :, columns], axis=0)
    return np.concatenate((features, medians[inverse]), axis=2)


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


class StockGRU(nn.Module):
    def __init__(self, minutes, channels, stock_count):
        super().__init__()
        self.embedding = nn.Embedding(stock_count + 1, 8, padding_idx=0)
        self.network = VolatilityNet("gru", minutes, channels + 8)

    def forward(self, features, stock_codes):
        identity = self.embedding(stock_codes).unsqueeze(1).expand(-1, features.shape[1], -1)
        return self.network(torch.cat((features, identity), dim=-1))


def train_neural(name, train_x, train_y, valid_x, args, device, stock_ids=None, average_weights=False):
    # Fit the scaler on training windows only and share each channel's scale across minutes.
    center = train_x.mean(axis=(0, 1))
    spread = train_x.std(axis=(0, 1))
    spread[spread == 0] = 1
    y_scale = float(np.median(train_y))
    train_inputs = [torch.from_numpy((train_x - center) / spread)]
    valid_inputs = [torch.from_numpy((valid_x - center) / spread)]
    if stock_ids is not None:
        train_ids, valid_ids = stock_ids
        categories = pd.Index(np.unique(train_ids))
        for inputs, ids in [(train_inputs, train_ids), (valid_inputs, valid_ids)]:
            # get_indexer returns -1 for a stock absent from the training fold.
            codes = categories.get_indexer(ids).astype("int64") + 1
            inputs.append(torch.from_numpy(codes))
    dataset = TensorDataset(*train_inputs, torch.from_numpy(train_y / y_scale))
    # Index all rows in a batch together. RandomSampler preserves the original shuffle order.
    sampler = BatchSampler(RandomSampler(dataset), args.batch_size, drop_last=False)
    batches = DataLoader(dataset, batch_size=None, sampler=sampler)

    torch.manual_seed(args.training_seed)
    minutes, channels = train_x.shape[1:]
    if name == "stock_gru":
        model = StockGRU(minutes, channels, len(categories))
    elif name == "tcn":
        model = TemporalConvNet(channels)
    elif name == "attention":
        model = MinuteAttention(minutes, channels)
    else:
        model = VolatilityNet(name, minutes, channels)
    model = model.to(device)
    averaged = AveragedModel(model) if average_weights else None
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for epoch in range(args.epochs):
        for *inputs, targets in batches:
            inputs = [tensor.to(device) for tensor in inputs]
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = ((model(*inputs) / targets - 1) ** 2).mean()
            loss.backward()
            optimizer.step()
        if averaged is not None and epoch >= args.epochs // 2:
            averaged.update_parameters(model)

    if averaged is not None:
        # Copy into the original model to retain cuDNN's packed GRU weights at inference.
        model.load_state_dict(averaged.module.state_dict())
    model.eval()
    with torch.inference_mode():
        predictions = [
            model(*(tensor.to(device) for tensor in batch)).cpu().numpy()
            for batch in zip(*(tensor.split(args.batch_size) for tensor in valid_inputs), strict=True)
        ]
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
    stock_ids = data["stock_ids"]
    rv_index = data["feature_names"].tolist().index("wap_rv")
    predictions = pd.DataFrame({"stock_id": stock_ids, "time_id": time_ids, "target": targets})
    fold_scores = []
    splits = GroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    if any(name.startswith("market_") for name in args.models):
        market_x = market_features(features, data["feature_names"].tolist(), time_ids)
    if any("ratio_gru" in name for name in args.models):
        observed_rv = np.linalg.norm(features[:, :, rv_index], axis=1)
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
                x = market_x if name.startswith("market_") else features
                architecture = name.removeprefix("market_")
                if name == "market_rv_gru":
                    # market_features appends market RV first, then market spread.
                    x, architecture = market_x[:, :, :-1], "gru"
                if architecture == "ratio_gru":
                    # The fold's floor keeps the ratio defined even after a flat book window.
                    scale = np.maximum(observed_rv, 0.1 * np.median(train_y))
                    ratio = train_neural("gru", x[train], train_y / scale[train], x[valid], args, device)
                    predicted = ratio * scale[valid]
                elif architecture in ("stock_gru", "stock_gru_swa"):
                    predicted = train_neural(
                        "stock_gru", x[train], train_y, x[valid], args, device,
                        stock_ids=(stock_ids[train], stock_ids[valid]), average_weights=architecture.endswith("_swa"),
                    )
                else:
                    predicted = train_neural(architecture, x[train], train_y, x[valid], args, device)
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
    parser.add_argument("--models", nargs="+", choices=MODELS + EXTENSIONS, default=MODELS)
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
