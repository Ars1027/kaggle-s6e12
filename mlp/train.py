"""Run from the repository root or in a Kaggle Notebook with S6E12 attached."""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from networks import make_model


@dataclass(frozen=True)
class Config:
    bins: int
    dropout: float = 0.20
    extra: bool = False
    model: str = "mlp"


PLE_COLUMNS = (
    "engagement_score",
    "burnout_score",
    "manager_support_score",
    "overtime_hours_per_week",
    "work_life_balance_score",
)
SEEDS = (42, 137, 2026)
# (quantile intervals, dropout). Screen each configuration on the same seed.
CONFIGS = (Config(0, 0.15), Config(8, 0.10), Config(16))


def data_dir():
    slug = "playground-series-s6e12"
    for folder in (
        Path("data"),
        Path("/kaggle/input/competitions") / slug,
        Path("/kaggle/input") / slug,
    ):
        if all(
            (folder / name).is_file()
            for name in ("train.csv", "test.csv", "sample_submission.csv")
        ):
            return folder
    raise FileNotFoundError(
        "Attach playground-series-s6e12 or place the three official CSVs in data/"
    )


def load_data(folder):
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample = pd.read_csv(folder / "sample_submission.csv")
    for df in (train, test, sample):
        if df.id.isna().any() or not df.id.is_unique:
            raise ValueError("Missing or duplicate id")
    if len(test) != len(sample) or not sample.id.isin(test.id).all():
        raise ValueError("Test IDs differ from sample_submission.csv")
    test = test.set_index("id").loc[sample.id]
    target = train.pop("attrition").map({"Yes": 1, "No": 0})
    if target.isna().any() or target.nunique() != 2 or target.value_counts().min() < 5:
        raise ValueError(
            "Expected at least five Yes and five No labels for stratified CV"
        )
    y = target.to_numpy(dtype=np.int64)
    ids = train.pop("id")
    features = train.columns.drop("fold", errors="ignore")
    # Only transforms run on the combined rows. Fitting uses training indices throughout.
    x = pd.concat([train[features], test[features]], ignore_index=True)
    return x, y, ids, sample.id


def piecewise(values, fit, bins):
    """One ramp per quantile interval, saturated outside that interval."""
    knots = np.unique(
        np.quantile(values[fit], np.linspace(0, 1, bins + 1)).astype(np.float32)
    )
    if len(knots) < 2:
        return np.empty((len(values), 0), dtype=np.float32)
    ramps = values[:, None] - knots[:-1]
    ramps /= np.diff(knots)
    return np.clip(ramps, 0, 1, out=ramps)


def extra_features(numeric, fit):
    """Log-counts and decimal digits. No labels or held-out frequency tables."""
    columns = []
    for name, series in numeric.items():
        train = series.iloc[fit]
        counts = train.value_counts()
        freq = series.map(counts).fillna(0).to_numpy(dtype=np.float32)
        columns.append(np.log1p(freq))
        if name == "monthly_income":
            income = np.rint(series.to_numpy()).astype(np.int64)
            columns.extend([(income // 100) % 10, income % 100])
        elif (train % 1 != 0).any():
            # Round to hundredths first, avoiding float truncation of e.g. 8.30.
            scaled = np.rint(series.to_numpy(dtype=np.float64) * 100).astype(np.int64)
            columns.extend([scaled // 100, (scaled // 10) % 10, scaled % 10])
    raw = np.column_stack(columns).astype(np.float32)
    normalized = StandardScaler().fit(raw[fit]).transform(raw)
    return np.clip(normalized, -5, 5)


def encode(x, fit, config):
    numeric = x.select_dtypes(include="number")
    medians = numeric.iloc[fit].median().fillna(0)
    numeric = numeric.fillna(medians)
    values = numeric.to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(values[fit])
    blocks = [scaler.transform(values)]
    categories = x.drop(columns=numeric.columns).astype("string").fillna("<missing>")
    if categories.shape[1]:
        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        encoder.fit(categories.iloc[fit])
        blocks.append(encoder.transform(categories))
    if config.bins:
        for name in numeric.columns.intersection(PLE_COLUMNS):
            col = values[:, numeric.columns.get_loc(name)]
            blocks.append(piecewise(col, fit, config.bins))
    if config.extra:
        blocks.append(extra_features(numeric, fit))
    return torch.from_numpy(np.concatenate(blocks, axis=1))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return (
        torch.cat([model(batch).sigmoid().mean(dim=1) for batch in x.split(8192)])
        .cpu()
        .numpy()
    )


def fit_fold(x, y, fit, valid, config, seed):
    torch.manual_seed(seed)
    model = make_model(config.model, x.shape[1], config.dropout).to(x.device)
    lr = 0.003 if config.model == "mlp" else 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss = nn.BCEWithLogitsLoss()
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_idx = torch.as_tensor(fit, device=x.device)
    x_val = x[torch.as_tensor(valid, device=x.device)]
    target = torch.as_tensor(y, dtype=torch.float32, device=x.device)
    best_auc = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_idx[torch.randperm(len(fit), device=x.device)]
        for idx in order.split(4096):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[idx])
            # Each TabM member gets its own loss. Only inference averages probabilities.
            loss(logits, target[idx].unsqueeze(1).expand_as(logits)).backward()
            optimizer.step()
        scheduler.step()
        pred = predict(model, x_val)
        auc = roc_auc_score(y[valid], pred)
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state, best_pred = deepcopy(model.state_dict()), pred
        elif epoch - best_epoch >= 5:
            break
    model.load_state_dict(best_state)
    print(f"  seed={seed} epoch={best_epoch} AUC={best_auc:.7f}", flush=True)
    return best_pred, predict(model, x[len(y) :])


def cross_validate(x, y, splits, config, seeds, device):
    oof = np.empty((len(seeds), len(y)), dtype=np.float64)
    test = np.zeros((len(seeds), len(x) - len(y)), dtype=np.float64)
    for fold, (fit, valid) in enumerate(splits):
        print(f"{config} fold={fold}", flush=True)
        encoded = encode(x, fit, config).to(device)
        for i, seed in enumerate(seeds):
            oof[i, valid], pred = fit_fold(encoded, y, fit, valid, config, seed)
            test[i] += pred / len(splits)
        del encoded
    return oof, test


@dataclass
class Result:
    name: str
    auc: float
    oof: np.ndarray
    test: np.ndarray


def experiment(x, y, splits, device, round2):
    def score(name, oof, test):
        auc = roc_auc_score(y, oof)
        print(f"{name} OOF AUC={auc:.7f}", flush=True)
        return Result(name, auc, oof, test)

    def run(config, seeds):
        oof, test = cross_validate(x, y, splits, config, seeds, device)
        return [
            score(f"{config} seed={seed}", oof[i], test[i])
            for i, seed in enumerate(seeds)
        ]

    def average(name, results):
        return score(
            name,
            np.mean([r.oof for r in results], axis=0),
            np.mean([r.test for r in results], axis=0),
        )

    # Screen with a single seed before spending more time on the leading model.
    configs = (Config(16), Config(32), Config(64)) if round2 else CONFIGS
    first = {config: run(config, SEEDS[:1])[0] for config in configs}
    if round2:
        best_bins = max(first, key=lambda c: first[c].auc)
        extra = replace(best_bins, extra=True)
        first[extra] = run(extra, SEEDS[:1])[0]
        features = max(first, key=lambda c: first[c].auc)
        for arch in ("resnet", "tabm"):
            config = replace(features, model=arch)
            first[config] = run(config, SEEDS[:1])[0]

    candidates = list(first.values())

    def extend(config):
        additional = run(config, SEEDS[1:])
        mean = average(f"{config} seeds={SEEDS}", [first[config], *additional])
        candidates.extend([*additional, mean])
        return mean

    if round2:
        # A matched control lets us isolate the gain over round one in this run.
        control = Config(16)
        challenger = max((c for c in first if c != control), key=lambda c: first[c].auc)
        baseline = extend(control)
        enhanced = extend(challenger)
        candidates.append(
            average(f"50% control + 50% {enhanced.name}", [baseline, enhanced])
        )
    else:
        extend(max(first, key=lambda c: first[c].auc))

    selected = max(candidates, key=lambda r: r.auc)
    if round2:
        deltas = [
            roc_auc_score(y[val], selected.oof[val])
            - roc_auc_score(y[val], baseline.oof[val])
            for _, val in splits
        ]
        print(f"Selected vs control: OOF delta={selected.auc - baseline.auc:+.7f}")
        print("Fold deltas:", np.round(deltas, 7))
    return selected


def main(round2=False):
    x, y, ids, test_ids = load_data(data_dir())
    ple = x.select_dtypes(include="number").columns.intersection(PLE_COLUMNS)
    if ple.empty:
        raise ValueError("No numeric PLE columns found. Check the S6E12 data schema.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"{device} | train={len(y)} test={len(test_ids)} features={x.shape[1]}",
        flush=True,
    )
    print(f"PLE columns: {ple.tolist()}", flush=True)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(ids, y))
    folds = np.empty(len(y), dtype=np.int8)
    for k, (_, valid) in enumerate(splits):
        folds[valid] = k

    selected = experiment(x, y, splits, device, round2)
    out = Path("artifacts/round2/mlp" if round2 else "artifacts/mlp")
    out.mkdir(parents=True, exist_ok=True)
    for pred in (selected.oof, selected.test):
        if not np.all((pred >= 0) & (pred <= 1)):
            raise ValueError("Invalid probabilities")
    pd.DataFrame({"id": ids, "fold": folds, "pred": selected.oof}).to_csv(
        out / "oof.csv", index=False
    )
    pd.DataFrame({"id": test_ids, "attrition": selected.test}).to_csv(
        out / "test.csv", index=False
    )
    print(f"Selected {selected.name} OOF AUC={selected.auc:.7f} -> {out.resolve()}")
    return selected.auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--round2",
        action="store_true",
        help="Compare finer ramps, extra features, ResNet and TabM",
    )
    main(round2=parser.parse_args().round2)
