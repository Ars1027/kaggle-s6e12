"""Shallow LightGBM with optional hierarchical target encoding and L2-logistic init logit.

Run from the repository root:

    python lgbm/train.py                  # baseline search + enhanced, keep best OOF AUC
    python lgbm/train.py --mode baseline  # only issue #2 (raw features)
    python lgbm/train.py --mode enhanced  # only issue #4 (hierarchical TE + LR init)

Only the three official CSVs are read. Nothing is downloaded and id/attrition/fold are
never used as features. Outputs are artifacts/lgbm/oof.csv and artifacts/lgbm/test.csv.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

SLUG = "playground-series-s6e12"
ID_COL = "id"
TARGET_COL = "attrition"
N_SPLITS = 5
SEED = 42
INNER_SPLITS = 5
INNER_SEED = 42
LEARNING_RATE = 0.03
MAX_ROUNDS = 4000
EARLY_STOPPING_ROUNDS = 200

# Numeric well-being / workload / career columns with a useful exact-value layer.
TE_COLUMNS = (
    "engagement_score",
    "burnout_score",
    "manager_support_score",
    "work_life_balance_score",
    "overtime_hours_per_week",
    "salary_hike_pct",
    "years_since_promotion",
    "performance_rating",
)
TE_BINS = 16
TE_ALPHA_BIN = 50.0
TE_ALPHA_VALUE = 20.0
MAX_EXACT_VALUES = 65536

LR_BINS = 16
LR_C = 1.0
LR_MAX_ITER = 300
LR_TOL = 1e-3

# Baseline starts from 6 leaves and 0.03 learning rate, then selects on 5-fold OOF AUC.
@dataclass(frozen=True)
class LGBConfig:
    num_leaves: int = 6
    min_child_samples: int = 100
    lambda_l2: float = 1.0


BASE_CONFIG = LGBConfig()
LEAVES_GRID = (4, 6, 16)
MIN_CHILD_GRID = (50, 100, 300)
L2_GRID = (0.0, 1.0, 10.0)


@dataclass
class CVResult:
    name: str
    config: LGBConfig
    oof: np.ndarray
    test: np.ndarray
    auc: float = 0.0
    fold_aucs: list[float] = field(default_factory=list)
    best_iters: list[int] = field(default_factory=list)


def find_data_dir(explicit: Path | None = None) -> Path:
    """Locate the official CSVs in data/ or in a Kaggle server input mount."""
    required = ("train.csv", "test.csv", "sample_submission.csv")
    if explicit is not None:
        folder = Path(explicit)
        if all((folder / name).is_file() for name in required):
            return folder
        raise FileNotFoundError(f"{folder} must contain {', '.join(required)}")

    root = Path(__file__).resolve().parent.parent
    candidates = (
        root / "data",
        Path.cwd() / "data",
        Path("/kaggle/input/competitions") / SLUG,
        Path("/kaggle/input") / SLUG,
    )
    for folder in candidates:
        if all((folder / name).is_file() for name in required):
            return folder

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for train_path in kaggle_input.rglob("train.csv"):
            folder = train_path.parent
            if all((folder / name).is_file() for name in required):
                return folder
    raise FileNotFoundError(
        "Place train.csv, test.csv and sample_submission.csv in data/ or attach "
        f"the {SLUG} dataset on Kaggle; optionally pass --data-dir."
    )


def load_data(folder: Path):
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample = pd.read_csv(folder / "sample_submission.csv")

    for name, frame in (("train.csv", train), ("test.csv", test), ("sample_submission.csv", sample)):
        if ID_COL not in frame.columns:
            raise ValueError(f"{name} has no {ID_COL} column")
        if frame[ID_COL].isna().any() or not frame[ID_COL].is_unique:
            raise ValueError(f"{name} has missing or duplicate ids")
    if len(test) != len(sample) or not sample[ID_COL].isin(test[ID_COL]).all():
        raise ValueError("Test IDs differ from sample_submission.csv")
    if TARGET_COL not in train.columns:
        raise ValueError(f"train.csv has no {TARGET_COL} column")

    target = train[TARGET_COL].map({"Yes": 1, "No": 0})
    if (
        target.isna().any()
        or target.nunique() != 2
        or target.value_counts().min() < 5
    ):
        raise ValueError("Expected attrition mapped from Yes/No with both classes present")
    y = target.to_numpy(dtype=np.int64)

    features = [c for c in train.columns if c not in (ID_COL, TARGET_COL, "fold")]
    missing = [c for c in features if c not in test.columns]
    if missing:
        raise ValueError(f"test.csv is missing feature columns: {missing[:5]}")

    ids = train[ID_COL].reset_index(drop=True)
    sample_ids = sample[ID_COL].reset_index(drop=True)
    x = train[features].reset_index(drop=True)
    x_test = (
        test.set_index(ID_COL)
        .loc[sample_ids.to_numpy(), features]
        .reset_index(drop=True)
    )
    return x, x_test, y, ids, sample_ids


def split_columns(x: pd.DataFrame):
    numeric = [
        c
        for c in x.columns
        if pd.api.types.is_numeric_dtype(x[c]) and not pd.api.types.is_bool_dtype(x[c])
    ]
    categorical = [c for c in x.columns if c not in numeric]
    return numeric, categorical


def select_te_columns(x: pd.DataFrame, numeric_cols) -> list[str]:
    chosen = [c for c in TE_COLUMNS if c in numeric_cols]
    if not chosen:
        chosen = [
            c for c in numeric_cols if 1 < x[c].nunique(dropna=True) <= 120
        ][: len(TE_COLUMNS)]
    if not chosen:
        raise ValueError("No suitable numeric columns found for hierarchical target encoding")
    return chosen


def make_folds(y: np.ndarray):
    splits = []
    folds = np.empty(len(y), dtype=np.int8)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (fit_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y)):
        splits.append((fit_idx, valid_idx))
        folds[valid_idx] = fold
    return splits, folds


class RawFeatureEncoder:
    """Keep numeric columns as numbers; build categorical vocabularies on fitting rows only."""

    def __init__(self, numeric_cols, categorical_cols):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.vocab_: dict[str, list[str]] = {}

    def fit(self, frame: pd.DataFrame):
        self.vocab_ = {}
        for col in self.categorical_cols:
            clean = (
                frame[col]
                .reset_index(drop=True)
                .astype("string")
                .fillna("<missing>")
                .astype(str)
            )
            self.vocab_[col] = sorted(clean.unique().tolist())
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=np.arange(len(frame)))
        for col in self.numeric_cols:
            out[col] = frame[col].to_numpy(dtype=np.float32)
        for col in self.categorical_cols:
            clean = (
                frame[col]
                .reset_index(drop=True)
                .astype("string")
                .fillna("<missing>")
                .astype(str)
            )
            out[col] = pd.Categorical(clean, categories=self.vocab_[col]).codes.astype(np.int32)
        return out


class HierarchicalTargetEncoder:
    """Three-level target encoding: global -> quantile bin -> exact value.

    Smoothed statistic: (positives + alpha * parent_probability) / (count + alpha).
    Unseen exact values fall back to their coarse bin; unseen bins/missing fall back to global.
    """

    def __init__(
        self,
        columns,
        n_bins: int = TE_BINS,
        alpha_bin: float = TE_ALPHA_BIN,
        alpha_value: float = TE_ALPHA_VALUE,
    ):
        self.columns = list(columns)
        self.n_bins = max(2, int(n_bins))
        self.alpha_bin = float(alpha_bin)
        self.alpha_value = float(alpha_value)
        self.global_ = 0.5
        self.thresholds_: dict[str, np.ndarray] = {}
        self.bin_probs_: dict[str, np.ndarray] = {}
        self.exact_values_: dict[str, np.ndarray] = {}
        self.exact_probs_: dict[str, np.ndarray] = {}

    @staticmethod
    def _bin_codes(thresholds: np.ndarray, values: np.ndarray) -> np.ndarray:
        if thresholds.size == 0:
            return np.zeros(len(values), dtype=np.int64)
        return np.searchsorted(thresholds, values, side="left")

    def fit(self, frame: pd.DataFrame, target: np.ndarray):
        y = np.asarray(target, dtype=np.float64)
        n = len(y)
        self.global_ = (
            (y.sum() + self.alpha_bin * 0.5) / (n + self.alpha_bin)
            if n
            else 0.5
        )
        probs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]

        for col in self.columns:
            values = frame[col].to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            fv = values[finite]
            fy = y[finite]

            thresholds = (
                np.unique(np.quantile(fv, probs)) if fv.size else np.array([], dtype=np.float64)
            )
            self.thresholds_[col] = thresholds
            n_bins = len(thresholds) + 1

            if fv.size:
                codes = self._bin_codes(thresholds, fv)
                counts = np.bincount(codes, minlength=n_bins).astype(np.float64)
                positives = np.bincount(codes, weights=fy, minlength=n_bins)
                bin_probs = (positives + self.alpha_bin * self.global_) / (
                    counts + self.alpha_bin
                )
            else:
                bin_probs = np.full(n_bins, self.global_, dtype=np.float64)
            self.bin_probs_[col] = bin_probs

            if fv.size:
                unique_values, inverse = np.unique(fv, return_inverse=True)
            else:
                unique_values = np.array([], dtype=np.float64)
                inverse = np.array([], dtype=np.int64)

            if unique_values.size and unique_values.size <= MAX_EXACT_VALUES:
                counts = np.bincount(inverse, minlength=unique_values.size).astype(np.float64)
                positives = np.bincount(inverse, weights=fy, minlength=unique_values.size)
                bin_parent = bin_probs[
                    self._bin_codes(
                        thresholds,
                        unique_values.astype(np.float64),
                    )
                ]
                exact_probs = (positives + self.alpha_value * bin_parent) / (
                    counts + self.alpha_value
                )
                self.exact_values_[col] = unique_values.astype(np.float64)
                self.exact_probs_[col] = exact_probs
            else:
                # High-cardinality or empty column: exact layer is unnecessary; bin layer remains.
                self.exact_values_[col] = np.array([], dtype=np.float64)
                self.exact_probs_[col] = np.array([], dtype=np.float64)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(frame), len(self.columns)), dtype=np.float32)
        for j, col in enumerate(self.columns):
            values = frame[col].to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            prob = np.full(len(values), self.global_, dtype=np.float64)

            if finite.any():
                thresholds = self.thresholds_[col]
                codes = self._bin_codes(thresholds, values[finite])
                codes = np.clip(codes, 0, len(self.bin_probs_[col]) - 1)
                prob[finite] = self.bin_probs_[col][codes]

                exact_values = self.exact_values_[col]
                if exact_values.size:
                    safe_values = np.where(finite, values, 0.0)
                    pos = np.searchsorted(exact_values, safe_values, side="left")
                    in_range = finite & (pos < exact_values.size)
                    safe_pos = np.minimum(pos, exact_values.size - 1)
                    found = in_range & (exact_values[safe_pos] == safe_values)
                    if found.any():
                        prob[found] = self.exact_probs_[col][safe_pos[found]]
            out[:, j] = prob.astype(np.float32)
        return out


class SparseFeatureEncoder:
    """Quantile-binned numeric columns plus one-hot categories for sparse L2 logistic regression."""

    def __init__(self, numeric_cols, categorical_cols, n_bins: int = LR_BINS):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.n_bins = max(2, int(n_bins))
        self.medians_: dict[str, float] = {}
        self.thresholds_: dict[str, np.ndarray] = {}
        self.num_encoder_: OneHotEncoder | None = None
        self.cat_encoder_: OneHotEncoder | None = None

    def _numeric_codes(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = {}
        for col in self.numeric_cols:
            values = frame[col].to_numpy(dtype=np.float64)
            values = np.where(np.isfinite(values), values, self.medians_[col])
            thresholds = self.thresholds_[col]
            if thresholds.size:
                codes = np.searchsorted(thresholds, values, side="left")
            else:
                codes = np.zeros(len(values), dtype=np.int64)
            data[col] = codes.astype(np.int64)
        return pd.DataFrame(data, index=np.arange(len(frame)))

    @staticmethod
    def _cat_strings(frame: pd.DataFrame, categorical_cols) -> pd.DataFrame:
        block = (
            frame[categorical_cols]
            .reset_index(drop=True)
            .astype("string")
            .fillna("<missing>")
            .astype(str)
        )
        block.index = np.arange(len(frame))
        return block

    def fit(self, frame: pd.DataFrame):
        probs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.medians_ = {}
        self.thresholds_ = {}
        for col in self.numeric_cols:
            values = frame[col].to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            median = float(np.median(values[finite])) if finite.any() else 0.0
            self.medians_[col] = median
            filled = np.where(finite, values, median)
            self.thresholds_[col] = (
                np.unique(np.quantile(filled, probs)) if filled.size else np.array([])
            )

        if self.numeric_cols:
            codes = self._numeric_codes(frame)
            self.num_encoder_ = OneHotEncoder(
                handle_unknown="ignore", sparse_output=True, dtype=np.float32
            )
            self.num_encoder_.fit(codes)
            del codes
        else:
            self.num_encoder_ = None

        if self.categorical_cols:
            cats = self._cat_strings(frame, self.categorical_cols)
            self.cat_encoder_ = OneHotEncoder(
                handle_unknown="ignore", sparse_output=True, dtype=np.float32
            )
            self.cat_encoder_.fit(cats)
            del cats
        else:
            self.cat_encoder_ = None
        return self

    def transform(self, frame: pd.DataFrame):
        blocks = []
        if self.num_encoder_ is not None:
            blocks.append(self.num_encoder_.transform(self._numeric_codes(frame)))
        if self.cat_encoder_ is not None:
            blocks.append(
                self.cat_encoder_.transform(self._cat_strings(frame, self.categorical_cols))
            )
        if not blocks:
            raise ValueError("No features available for logistic regression")
        if len(blocks) == 1:
            return blocks[0].tocsr()
        return sparse.hstack(blocks, format="csr")


def make_logistic() -> LogisticRegression:
    return LogisticRegression(
        C=LR_C,
        penalty="l2",
        solver="lbfgs",
        max_iter=LR_MAX_ITER,
        tol=LR_TOL,
        random_state=SEED,
    )


def best_iteration(booster: lgb.Booster) -> int:
    iteration = int(getattr(booster, "best_iteration", 0) or 0)
    if iteration <= 0:
        iteration = int(booster.current_iteration())
    return max(1, iteration)


def lgb_params(config: LGBConfig, use_init_score: bool = False) -> dict:
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": LEARNING_RATE,
        "num_leaves": int(config.num_leaves),
        "min_child_samples": int(config.min_child_samples),
        "lambda_l2": float(config.lambda_l2),
        "max_bin": 255,
        "seed": SEED,
        "bagging_seed": SEED,
        "feature_fraction_seed": SEED,
        "data_random_seed": SEED,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    if use_init_score:
        params["boost_from_average"] = False
    return params


def train_baseline_fold(
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    valid_frame: pd.DataFrame,
    y_valid: np.ndarray,
    test_frame: pd.DataFrame,
    config: LGBConfig,
    categorical_cols,
    max_rounds: int,
    early_rounds: int,
):
    dtrain = lgb.Dataset(
        train_frame,
        label=y_train,
        categorical_feature=list(categorical_cols),
    )
    dvalid = lgb.Dataset(
        valid_frame,
        label=y_valid,
        reference=dtrain,
    )
    booster = lgb.train(
        lgb_params(config),
        dtrain,
        num_boost_round=max_rounds,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(early_rounds, verbose=False)],
    )
    best = best_iteration(booster)
    valid_pred = booster.predict(valid_frame, num_iteration=best)
    test_pred = booster.predict(test_frame, num_iteration=best)
    auc = float(roc_auc_score(y_valid, valid_pred))
    return valid_pred, test_pred, best, auc


def evaluate_baseline_configs(
    x: pd.DataFrame,
    x_test: pd.DataFrame,
    y: np.ndarray,
    splits,
    numeric_cols,
    categorical_cols,
    configs,
    cache: dict[LGBConfig, CVResult],
    max_rounds: int,
    early_rounds: int,
):
    missing = [cfg for cfg in configs if cfg not in cache]
    if not missing:
        return
    for fold, (fit_idx, valid_idx) in enumerate(splits):
        print(f"[baseline] fold={fold} training {len(missing)} config(s)", flush=True)
        encoder = RawFeatureEncoder(numeric_cols, categorical_cols).fit(x.iloc[fit_idx])
        train_frame = encoder.transform(x.iloc[fit_idx])
        valid_frame = encoder.transform(x.iloc[valid_idx])
        test_frame = encoder.transform(x_test)
        del encoder
        for cfg in missing:
            valid_pred, test_pred, best, fold_auc = train_baseline_fold(
                train_frame,
                y[fit_idx],
                valid_frame,
                y[valid_idx],
                test_frame,
                cfg,
                categorical_cols,
                max_rounds,
                early_rounds,
            )
            if cfg not in cache:
                cache[cfg] = CVResult(
                    name="baseline",
                    config=cfg,
                    oof=np.empty(len(y), dtype=np.float64),
                    test=np.zeros(len(x_test), dtype=np.float64),
                )
            result = cache[cfg]
            result.oof[valid_idx] = valid_pred
            result.test += test_pred / len(splits)
            result.fold_aucs.append(fold_auc)
            result.best_iters.append(best)
        del train_frame, valid_frame, test_frame

    for cfg in missing:
        result = cache[cfg]
        result.auc = float(roc_auc_score(y, result.oof))
        folds_text = " ".join(f"{a:.7f}" for a in result.fold_aucs)
        print(
            f"  {cfg} OOF AUC={result.auc:.7f} folds=[{folds_text}] "
            f"rounds={result.best_iters}",
            flush=True,
        )


def tune_baseline(
    x: pd.DataFrame,
    x_test: pd.DataFrame,
    y: np.ndarray,
    splits,
    numeric_cols,
    categorical_cols,
    max_rounds: int,
    early_rounds: int,
):
    cache: dict[LGBConfig, CVResult] = {}
    best = BASE_CONFIG

    stages = (
        ("num_leaves", LEAVES_GRID, lambda cfg, value: replace(cfg, num_leaves=value)),
        (
            "min_child_samples",
            MIN_CHILD_GRID,
            lambda cfg, value: replace(cfg, min_child_samples=value),
        ),
        ("lambda_l2", L2_GRID, lambda cfg, value: replace(cfg, lambda_l2=value)),
    )
    for stage_no, (field_name, grid, builder) in enumerate(stages, start=1):
        print(f"\n=== Baseline selection {stage_no}/3: {field_name} ===", flush=True)
        candidates = [builder(best, value) for value in grid]
        evaluate_baseline_configs(
            x,
            x_test,
            y,
            splits,
            numeric_cols,
            categorical_cols,
            candidates,
            cache,
            max_rounds,
            early_rounds,
        )
        best = max(candidates, key=lambda cfg: cache[cfg].auc)
        print(
            f"Selected {field_name}={getattr(best, field_name)} "
            f"OOF AUC={cache[best].auc:.7f}",
            flush=True,
        )

    result = cache[best]
    result.name = "baseline"
    print(f"\nBest baseline config: {best} OOF AUC={result.auc:.7f}", flush=True)
    return best, result


def run_enhanced_fold(
    x: pd.DataFrame,
    x_test: pd.DataFrame,
    y: np.ndarray,
    fit_idx: np.ndarray,
    valid_idx: np.ndarray,
    config: LGBConfig,
    numeric_cols,
    categorical_cols,
    te_cols,
    max_rounds: int,
    early_rounds: int,
):
    """One outer fold: inner cross-fitting for train, outer mapping for valid/test."""
    x_fit = x.iloc[fit_idx]
    x_valid = x.iloc[valid_idx]
    y_fit = y[fit_idx]
    y_valid = y[valid_idx]
    te_names = [f"te_{col}" for col in te_cols]

    # Inner cross-fitting gives each outer-training row an out-of-fold TE value and LR logit.
    inner_te = np.empty((len(fit_idx), len(te_cols)), dtype=np.float64)
    inner_init = np.empty(len(fit_idx), dtype=np.float64)
    inner_splitter = StratifiedKFold(
        n_splits=INNER_SPLITS, shuffle=True, random_state=INNER_SEED
    )
    for inner_fold, (tr_pos, va_pos) in enumerate(
        inner_splitter.split(np.zeros(len(y_fit)), y_fit)
    ):
        inner_train = x_fit.iloc[tr_pos]
        inner_valid = x_fit.iloc[va_pos]
        inner_y = y_fit[tr_pos]

        te_inner = HierarchicalTargetEncoder(te_cols).fit(inner_train, inner_y)
        inner_te[va_pos] = te_inner.transform(inner_valid).astype(np.float64)
        del te_inner

        lr_encoder = SparseFeatureEncoder(numeric_cols, categorical_cols).fit(inner_train)
        lr_model = make_logistic().fit(
            lr_encoder.transform(inner_train),
            inner_y,
        )
        inner_init[va_pos] = lr_model.decision_function(lr_encoder.transform(inner_valid))
        del lr_encoder, lr_model

    # Outer-fold mapping fitted on the complete outer-training fold.
    outer_te = HierarchicalTargetEncoder(te_cols).fit(x_fit, y_fit)
    valid_te = outer_te.transform(x_valid)
    test_te = outer_te.transform(x_test)
    del outer_te

    outer_lr_encoder = SparseFeatureEncoder(numeric_cols, categorical_cols).fit(x_fit)
    outer_lr = make_logistic().fit(outer_lr_encoder.transform(x_fit), y_fit)
    valid_init = outer_lr.decision_function(outer_lr_encoder.transform(x_valid))
    test_init = outer_lr.decision_function(outer_lr_encoder.transform(x_test))
    del outer_lr_encoder, outer_lr

    raw_encoder = RawFeatureEncoder(numeric_cols, categorical_cols).fit(x_fit)
    train_frame = raw_encoder.transform(x_fit)
    valid_frame = raw_encoder.transform(x_valid)
    test_frame = raw_encoder.transform(x_test)
    del raw_encoder

    for j, name in enumerate(te_names):
        train_frame[name] = inner_te[:, j].astype(np.float32)
        valid_frame[name] = valid_te[:, j]
        test_frame[name] = test_te[:, j]

    dtrain = lgb.Dataset(
        train_frame,
        label=y_fit,
        init_score=inner_init,
        categorical_feature=list(categorical_cols),
    )
    dvalid = lgb.Dataset(
        valid_frame,
        label=y_valid,
        init_score=valid_init,
        reference=dtrain,
    )
    booster = lgb.train(
        lgb_params(config, use_init_score=True),
        dtrain,
        num_boost_round=max_rounds,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(early_rounds, verbose=False)],
    )
    best = best_iteration(booster)

    # The booster returns tree scores only; add the LR initial logit before sigmoid.
    valid_raw = booster.predict(valid_frame, num_iteration=best, raw_score=True)
    test_raw = booster.predict(test_frame, num_iteration=best, raw_score=True)
    valid_pred = expit(valid_raw + valid_init)
    test_pred = expit(test_raw + test_init)
    return valid_pred, test_pred, best


def run_enhanced(
    x: pd.DataFrame,
    x_test: pd.DataFrame,
    y: np.ndarray,
    splits,
    numeric_cols,
    categorical_cols,
    te_cols,
    config: LGBConfig,
    max_rounds: int,
    early_rounds: int,
) -> CVResult:
    oof = np.empty(len(y), dtype=np.float64)
    test = np.zeros(len(x_test), dtype=np.float64)
    result = CVResult(name="enhanced", config=config, oof=oof, test=test)
    for fold, (fit_idx, valid_idx) in enumerate(splits):
        started = time.time()
        valid_pred, test_pred, best = run_enhanced_fold(
            x,
            x_test,
            y,
            fit_idx,
            valid_idx,
            config,
            numeric_cols,
            categorical_cols,
            te_cols,
            max_rounds,
            early_rounds,
        )
        oof[valid_idx] = valid_pred
        test += test_pred / len(splits)
        fold_auc = float(roc_auc_score(y[valid_idx], valid_pred))
        result.fold_aucs.append(fold_auc)
        result.best_iters.append(best)
        print(
            f"[enhanced] fold={fold} AUC={fold_auc:.7f} best_iter={best} "
            f"elapsed={time.time() - started:.1f}s",
            flush=True,
        )
    result.auc = float(roc_auc_score(y, oof))
    folds_text = " ".join(f"{a:.7f}" for a in result.fold_aucs)
    print(
        f"Enhanced OOF AUC={result.auc:.7f} folds=[{folds_text}] rounds={result.best_iters}",
        flush=True,
    )
    return result


def save_artifacts(
    output_dir: Path,
    ids: pd.Series,
    sample_ids: pd.Series,
    folds: np.ndarray,
    result: CVResult,
):
    for name, pred in (("oof", result.oof), ("test", result.test)):
        if not np.all(np.isfinite(pred)) or not np.all((pred >= 0.0) & (pred <= 1.0)):
            raise ValueError(f"{name} predictions are not valid probabilities")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {ID_COL: ids.to_numpy(), "fold": folds.astype(int), "pred": result.oof}
    ).to_csv(output_dir / "oof.csv", index=False)
    pd.DataFrame(
        {ID_COL: sample_ids.to_numpy(), TARGET_COL: result.test}
    ).to_csv(output_dir / "test.csv", index=False)
    print(
        f"Saved {result.name} (OOF AUC={result.auc:.7f}) to "
        f"{(output_dir / 'oof.csv').resolve()} and {(output_dir / 'test.csv').resolve()}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "baseline", "enhanced"),
        default="auto",
        help="auto tunes baseline, runs enhanced and keeps the higher OOF AUC",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="folder with official CSVs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="prediction output folder (default: artifacts/lgbm)",
    )
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument(
        "--early-stopping-rounds", type=int, default=EARLY_STOPPING_ROUNDS
    )
    args = parser.parse_args()

    if args.max_rounds < 1 or args.early_stopping_rounds < 1:
        raise ValueError("max-rounds and early-stopping-rounds must be positive")

    root = Path(__file__).resolve().parent.parent
    output_dir = (
        Path(args.output_dir) if args.output_dir is not None else root / "artifacts" / "lgbm"
    )

    folder = find_data_dir(args.data_dir)
    print(f"Data directory: {folder.resolve()}", flush=True)
    x, x_test, y, ids, sample_ids = load_data(folder)
    if len(y) < N_SPLITS * 2:
        raise ValueError("Not enough training rows for stratified five-fold CV")

    numeric_cols, categorical_cols = split_columns(x)
    te_cols = select_te_columns(x, numeric_cols)
    splits, folds = make_folds(y)
    print(
        f"train={len(y)} test={len(x_test)} features={x.shape[1]} "
        f"numeric={len(numeric_cols)} categorical={len(categorical_cols)} "
        f"positives={int(y.sum())} ({y.mean():.4f})",
        flush=True,
    )
    print(f"TE columns: {te_cols}", flush=True)

    if args.mode in ("auto", "baseline"):
        best_config, baseline = tune_baseline(
            x,
            x_test,
            y,
            splits,
            numeric_cols,
            categorical_cols,
            args.max_rounds,
            args.early_stopping_rounds,
        )
        if args.mode == "baseline":
            save_artifacts(output_dir, ids, sample_ids, folds, baseline)
            return
    else:
        best_config = BASE_CONFIG
        baseline = None
        print(
            f"Enhanced-only mode uses {best_config} (baseline tuning skipped)",
            flush=True,
        )

    print(f"\n=== Enhanced LightGBM: TE + L2 logistic init with {best_config} ===", flush=True)
    enhanced = run_enhanced(
        x,
        x_test,
        y,
        splits,
        numeric_cols,
        categorical_cols,
        te_cols,
        best_config,
        args.max_rounds,
        args.early_stopping_rounds,
    )

    if args.mode == "enhanced":
        save_artifacts(output_dir, ids, sample_ids, folds, enhanced)
        return

    print(
        f"\nComparison: baseline OOF AUC={baseline.auc:.7f}, "
        f"enhanced OOF AUC={enhanced.auc:.7f}",
        flush=True,
    )
    selected = enhanced if enhanced.auc > baseline.auc else baseline
    print(f"Selected: {selected.name}", flush=True)
    save_artifacts(output_dir, ids, sample_ids, folds, selected)


if __name__ == "__main__":
    main()
