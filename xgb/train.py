"""Run from the repository root or in a Kaggle Notebook with S6E12 attached.

Implements Z-TianX's two tasks:
  #3 shallow XGBoost on the official raw features
  #5 fold-local frequency, digit and interaction features (chosen by OOF AUC)

Writes paired artifacts/xgb/oof.csv and artifacts/xgb/test.csv.
On Kaggle the files are also written under /kaggle/working/ so they appear
directly in the notebook Output panel.
"""

import argparse
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

SEED = 42
SEEDS = (42, 137, 2026)
FREQUENCY_BINS = 16
JOINT_BINS = 10

# Joint-frequency pairs mentioned in issue #5, plus a few neighbouring weak-signal pairs.
INTERACTION_PAIRS = (
    ("engagement_score", "burnout_score"),
    ("overtime_hours_per_week", "manager_support_score"),
    ("engagement_score", "work_life_balance_score"),
    ("burnout_score", "overtime_hours_per_week"),
    ("engagement_score", "performance_rating"),
    ("engagement_score", "salary_hike_pct"),
)
INCOME_COLUMN = "monthly_income"


@dataclass(frozen=True)
class Config:
    depth: int = 3
    min_child_weight: float = 20.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 5.0
    extra: bool = False

    @property
    def name(self):
        return f"extra={self.extra} depth={self.depth} mcw={self.min_child_weight}"


GRID = (
    Config(depth=2),
    Config(depth=3),
    Config(depth=3, min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_lambda=10),
)


@dataclass
class Result:
    name: str
    auc: float
    config: Config
    seeds: tuple
    oof: np.ndarray
    test: np.ndarray


def _is_competition_dir(folder):
    return all(
        (folder / name).is_file()
        for name in ("train.csv", "test.csv", "sample_submission.csv")
    )


def data_dir():
    slug = "playground-series-s6e12"
    for folder in (
        Path("data"),
        Path("/kaggle/input/competitions") / slug,
        Path("/kaggle/input") / slug,
    ):
        if _is_competition_dir(folder):
            return folder
    # Attached competitions may mount under a different slug; locate whichever
    # directory holds all three official CSVs.
    matches = []
    for root in (Path("data"), Path("/kaggle/input")):
        if root.is_dir():
            for train_csv in root.rglob("train.csv"):
                folder = train_csv.parent
                if _is_competition_dir(folder):
                    matches.append(folder)
    if matches:
        matches.sort(key=lambda p: (slug not in str(p).lower(), len(str(p)), str(p)))
        return matches[0]
    kaggle_input = Path("/kaggle/input")
    listing = (
        sorted(p.name for p in kaggle_input.glob("*"))
        if kaggle_input.is_dir()
        else []
    )
    raise FileNotFoundError(
        "Attach playground-series-s6e12 or place the three official CSVs in data/. "
        f"/kaggle/input contains: {listing}"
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
    if set(features) != set(test.columns):
        raise ValueError("Train and test feature columns differ")
    # Only transforms run on the combined rows. Fitting uses training indices throughout.
    x = pd.concat([train[features], test[features]], ignore_index=True)
    return x, y, ids, sample.id


def resolve_device(choice):
    if choice == "cpu":
        return "cpu"
    try:
        import cupy  # noqa: F401
    except ImportError:
        if choice == "cuda":
            raise RuntimeError("device=cuda requires cupy to be installed")
        print("cupy unavailable, falling back to CPU", flush=True)
        return "cpu"
    return "cuda"


def quantile_bins(values, fit, bins):
    """Integer bin codes fitted on the training fold only."""
    edges = np.unique(
        np.quantile(values[fit], np.linspace(0, 1, bins + 1)).astype(np.float64)
    )
    if len(edges) < 2:
        return np.zeros(len(values), dtype=np.int64)
    return np.searchsorted(edges[1:-1], values, side="right").astype(np.int64)


def log_frequency(keys, fit):
    """Log exact-value / bin / joint count; unseen keys get count zero."""
    counts = pd.Series(keys[fit]).value_counts()
    freq = pd.Series(keys).map(counts).fillna(0).to_numpy(dtype=np.float32)
    return np.log1p(freq)


def decimal_scale(values, fit):
    """Smallest power-of-ten precision that reproduces the training-fold values."""
    sample = values[fit][np.isfinite(values[fit])]
    for scale in (1, 10, 100, 1000, 10000):
        if np.all(np.abs(sample * scale - np.rint(sample * scale)) < 1e-6):
            return scale
    return 100


def fold_features(x, fit, numeric_cols, cat_cols, extra):
    """Build the fold-local feature matrix; every statistic is fitted on `fit` only."""
    numeric = x[numeric_cols].astype(np.float64)
    medians = numeric.iloc[fit].median().fillna(0)
    numeric = numeric.fillna(medians)
    blocks = [numeric.to_numpy(dtype=np.float32)]

    if cat_cols:
        cats = x[cat_cols].astype("string").fillna("<missing>")
        encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        encoder.fit(cats.iloc[fit])
        blocks.append(encoder.transform(cats).astype(np.float32))

    if extra:
        for name in numeric_cols:
            series = numeric[name]
            values = series.to_numpy(dtype=np.float64)
            train_values = values[fit]
            # Exact value frequency and quantile-bin frequency, both fold-local.
            counts = pd.Series(train_values).value_counts()
            exact = pd.Series(values).map(counts).fillna(0).to_numpy(dtype=np.float32)
            blocks.append(np.log1p(exact)[:, None])
            codes = quantile_bins(values, fit, FREQUENCY_BINS)
            blocks.append(log_frequency(codes, fit)[:, None])

            scale = decimal_scale(values, fit)
            if scale > 1:
                # Scaled integer rounding avoids float-modulo artefacts such as 8.30 % 0.1.
                scaled = np.rint(np.nan_to_num(values) * scale).astype(np.int64)
                frac = scaled % scale
                blocks.append(
                    np.column_stack(
                        [
                            scaled // scale,
                            frac,
                            frac // (scale // 10),
                            frac % 10,
                        ]
                    ).astype(np.float32)
                )

        if INCOME_COLUMN in numeric.columns:
            income = np.rint(numeric[INCOME_COLUMN].to_numpy()).astype(np.int64)
            blocks.append(
                np.column_stack(
                    [(income // 100) % 10, income % 100, income % 10]
                ).astype(np.float32)
            )

        for name in cat_cols:
            cats = x[name].astype("string").fillna("<missing>")
            counts = cats.iloc[fit].value_counts()
            freq = cats.map(counts).fillna(0).to_numpy(dtype=np.float32)
            blocks.append(np.log1p(freq)[:, None])

        for left, right in INTERACTION_PAIRS:
            if left not in numeric.columns or right not in numeric.columns:
                continue
            a = quantile_bins(numeric[left].to_numpy(dtype=np.float64), fit, JOINT_BINS)
            b = quantile_bins(numeric[right].to_numpy(dtype=np.float64), fit, JOINT_BINS)
            joint = a * JOINT_BINS + b
            blocks.append(log_frequency(joint, fit)[:, None])

    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False)


def fit_fold(matrix, y, fit, valid, config, seed, max_rounds, early_stopping, device):
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        device=device,
        max_depth=config.depth,
        learning_rate=0.03,
        min_child_weight=config.min_child_weight,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        n_estimators=max_rounds,
        eval_metric="auc",
        n_jobs=-1,
        random_state=seed,
        verbosity=0,
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=early_stopping, save_best=True, maximize=True
            )
        ],
    )
    model.fit(
        matrix[fit],
        y[fit],
        eval_set=[(matrix[valid], y[valid])],
        verbose=False,
    )
    oof = model.predict_proba(matrix[valid])[:, 1]
    test = model.predict_proba(matrix[len(y) :])[:, 1]
    auc = roc_auc_score(y[valid], oof)
    print(
        f"  seed={seed} round={model.get_booster().best_iteration} AUC={auc:.7f}",
        flush=True,
    )
    return oof, test


def cross_validate(x, y, splits, config, seeds, numeric_cols, cat_cols, params):
    oof = np.empty((len(seeds), len(y)), dtype=np.float64)
    test = np.zeros((len(seeds), len(x) - len(y)), dtype=np.float64)
    for fold, (fit, valid) in enumerate(splits):
        print(f"{config.name} fold={fold}", flush=True)
        matrix = fold_features(x, fit, numeric_cols, cat_cols, config.extra)
        for i, seed in enumerate(seeds):
            oof[i, valid], pred = fit_fold(matrix, y, fit, valid, config, seed, **params)
            test[i] += pred / len(splits)
        del matrix
    return oof, test


def experiment(x, y, splits, numeric_cols, cat_cols, params, mode, seeds):
    def run(config, config_seeds):
        oof, test = cross_validate(
            x, y, splits, config, config_seeds, numeric_cols, cat_cols, params
        )
        score = roc_auc_score(y, oof.mean(axis=0))
        print(
            f"{config.name} seeds={config_seeds} OOF AUC={score:.7f}", flush=True
        )
        return Result(
            config.name, score, config, config_seeds, oof.mean(axis=0), test.mean(axis=0)
        )

    # #3: screen the shallow depth / regularisation grid on one canonical seed.
    baseline = max((run(config, (SEED,)) for config in GRID), key=lambda r: r.auc)
    print(f"Baseline winner: {baseline.name} OOF AUC={baseline.auc:.7f}", flush=True)
    if mode == "baseline":
        return baseline

    # #5: add fold-local frequency, digit and interaction features to that same entry.
    enhanced_config = replace(baseline.config, extra=True)
    enhanced = run(enhanced_config, (SEED,))
    candidates = [baseline, enhanced]
    if enhanced.auc > baseline.auc:
        multi = run(enhanced_config, seeds)
        candidates.append(multi)
    return max(candidates, key=lambda r: r.auc)


def save_predictions(out, ids, folds, test_ids, selected):
    """Write paired prediction CSVs; on Kaggle mirror them into /kaggle/working."""
    out = Path(out)
    working = Path("/kaggle/working")
    if working.is_dir() and not out.is_absolute():
        out = working / out
    out.mkdir(parents=True, exist_ok=True)
    frames = {
        "oof.csv": pd.DataFrame({"id": ids, "fold": folds, "pred": selected.oof}),
        "test.csv": pd.DataFrame({"id": test_ids, "attrition": selected.test}),
    }
    paths = []
    for name, frame in frames.items():
        path = out / name
        frame.to_csv(path, index=False)
        print(f"wrote {path} ({path.stat().st_size} bytes)", flush=True)
        paths.append(path)
    if working.is_dir():
        for path in paths:
            if path.parent.resolve() == working.resolve():
                continue
            target = working / path.name
            shutil.copyfile(path, target)
            print(f"copied {target} ({target.stat().st_size} bytes)", flush=True)
    return out, paths


def main(
    mode="both",
    device="auto",
    max_rounds=1500,
    early_stopping=100,
    seeds=SEEDS,
    output=Path("artifacts/xgb"),
):
    folder = data_dir()
    print(f"data folder: {folder}", flush=True)
    x, y, ids, test_ids = load_data(folder)
    numeric_cols = x.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in x.columns if c not in numeric_cols]
    device = resolve_device(device)
    print(
        f"{device} | train={len(y)} test={len(test_ids)} "
        f"numeric={len(numeric_cols)} categorical={len(cat_cols)}",
        flush=True,
    )
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ids, y))
    folds = np.empty(len(y), dtype=np.int8)
    for k, (_, valid) in enumerate(splits):
        folds[valid] = k

    selected = experiment(
        x,
        y,
        splits,
        numeric_cols,
        cat_cols,
        dict(max_rounds=max_rounds, early_stopping=early_stopping, device=device),
        mode,
        tuple(seeds),
    )
    for pred in (selected.oof, selected.test):
        if not np.all((pred >= 0) & (pred <= 1)):
            raise ValueError("Invalid probabilities")
    out, paths = save_predictions(output, ids, folds, test_ids, selected)
    print(
        f"Selected {selected.name} seeds={selected.seeds} "
        f"OOF AUC={selected.auc:.7f} -> {out.resolve()}",
        flush=True,
    )
    print(
        "Prediction files: "
        + ", ".join(f"{p} ({p.stat().st_size} bytes)" for p in paths),
        flush=True,
    )
    return selected.auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("both", "baseline"),
        default="both",
        help="both: compare #3 baseline and #5 enhanced and keep the best",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-rounds", type=int, default=1500)
    parser.add_argument("--early-stopping", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=Path("artifacts/xgb"))
    args = parser.parse_args(sys.argv[1:] if "ipykernel" not in sys.modules else [])
    main(
        mode=args.mode,
        device=args.device,
        max_rounds=args.max_rounds,
        early_stopping=args.early_stopping,
        seeds=args.seeds,
        output=args.output,
    )
