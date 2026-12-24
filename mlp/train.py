"""Run from the repository root or in a Kaggle Notebook with S6E12 attached."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn


PLE_COLUMNS = (
    "engagement_score",
    "burnout_score",
    "manager_support_score",
    "overtime_hours_per_week",
    "work_life_balance_score",
)
SEEDS = (42, 137, 2026)
# (quantile intervals, dropout). Screen each configuration on the same seed.
CONFIGS = ((0, 0.15), (8, 0.10), (16, 0.20))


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


def encode(x, fit, bins):
    numeric = x.select_dtypes(include="number")
    medians = numeric.iloc[fit].median().fillna(0)
    values = numeric.fillna(medians).to_numpy(dtype=np.float32)
    scaler = StandardScaler().fit(values[fit])
    blocks = [scaler.transform(values)]
    categories = x.drop(columns=numeric.columns).astype("string").fillna("<missing>")
    if categories.shape[1]:
        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        encoder.fit(categories.iloc[fit])
        blocks.append(encoder.transform(categories))
    if bins:
        for name in numeric.columns.intersection(PLE_COLUMNS):
            col = values[:, numeric.columns.get_loc(name)]
            blocks.append(piecewise(col, fit, bins))
    return torch.from_numpy(np.concatenate(blocks, axis=1))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return (
        torch.cat([model(batch).flatten().sigmoid() for batch in x.split(16384)])
        .cpu()
        .numpy()
    )


def fit_fold(x, y, fit, valid, dropout, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 128),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(128, 64),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(64, 1),
    ).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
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
            logits = model(x[idx]).flatten()
            loss(logits, target[idx]).backward()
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
    bins, dropout = config
    oof = np.empty((len(seeds), len(y)), dtype=np.float64)
    test = np.zeros((len(seeds), len(x) - len(y)), dtype=np.float64)
    for fold, (fit, valid) in enumerate(splits):
        print(f"bins={bins} dropout={dropout} fold={fold}", flush=True)
        encoded = encode(x, fit, bins).to(device)
        for i, seed in enumerate(seeds):
            oof[i, valid], pred = fit_fold(encoded, y, fit, valid, dropout, seed)
            test[i] += pred / len(splits)
        del encoded
    return oof, test


def main():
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

    best_auc = -1.0
    for config in CONFIGS:
        oof, test = cross_validate(x, y, splits, config, SEEDS[:1], device)
        auc = roc_auc_score(y, oof[0])
        print(f"config={config} seed={SEEDS[0]} OOF AUC={auc:.7f}", flush=True)
        if auc > best_auc:
            best_auc, best_config = auc, config
            best_oof, best_test = oof[0], test[0]

    # Reuse the winning run. Always average the same seed set for OOF and test.
    more_oof, more_test = cross_validate(x, y, splits, best_config, SEEDS[1:], device)
    all_oof = np.vstack([best_oof, more_oof])
    all_test = np.vstack([best_test, more_test])
    selected = SEEDS[:1]
    groups = [[i] for i in range(1, len(SEEDS))] + [list(range(len(SEEDS)))]
    for indices in groups:
        seeds = tuple(SEEDS[i] for i in indices)
        pred = all_oof[indices].mean(axis=0)
        auc = roc_auc_score(y, pred)
        print(f"config={best_config} seeds={seeds} OOF AUC={auc:.7f}", flush=True)
        if auc > best_auc:
            best_auc, selected = auc, seeds
            best_oof, best_test = pred, all_test[indices].mean(axis=0)

    out = Path("artifacts/mlp")
    out.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(best_test).all():
        raise ValueError("Non-finite test predictions")
    pd.DataFrame({"id": ids, "fold": folds, "pred": best_oof}).to_csv(
        out / "oof.csv", index=False
    )
    pd.DataFrame({"id": test_ids, "attrition": best_test}).to_csv(
        out / "test.csv", index=False
    )
    print(
        f"Selected {best_config} seeds={selected} OOF AUC={best_auc:.7f} -> {out.resolve()}"
    )


if __name__ == "__main__":
    main()
