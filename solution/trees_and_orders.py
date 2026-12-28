"""Fold-local features, shallow trees and fixed-order networks from V4."""

import gc
import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.special import logit
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from torch import nn

from .field import BATCH, DEVICE, init_model, tokens

XGB_ROUNDS, LGB_ROUNDS, PATIENCE = 4200, 4500, 220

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
            b = quantile_bins(
                numeric[right].to_numpy(dtype=np.float64), fit, JOINT_BINS
            )
            joint = a * JOINT_BINS + b
            blocks.append(log_frequency(joint, fit)[:, None])

    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False)


def encodings(x, y, fit):
    # 每个取值向粗箱收缩。训练行由内折交叉拟合，外折和测试集只用外折训练数据。
    numeric = x.select_dtypes(include="number").columns
    cat = [c for c in x if c not in numeric]
    raw = x[numeric].astype("float32")
    raw = raw.fillna(raw.iloc[fit].median().fillna(0))
    columns = [raw.to_numpy()]
    if cat:
        text = x[cat].astype("string").fillna("?")
        oh = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        columns.append(oh.fit(text.iloc[fit]).transform(text))
    inner = StratifiedKFold(5, shuffle=True, random_state=137)
    pairs = [(fit[i], fit[j]) for i, j in inner.split(fit, y[fit])]
    pairs.append((fit, np.flatnonzero(~np.isin(np.arange(len(x)), fit))))
    for name in numeric:
        vals = raw[name].to_numpy()
        # 整数编号只作查表键，分位点、频次和标签统计均限定在拟合行。
        keys, uniq = pd.factorize(vals)
        out = np.empty((len(x), 2), np.float32)
        for tr, va in pairs:
            yt = y[tr]
            edges = np.unique(np.quantile(vals[tr], np.linspace(0, 1, 33)[1:-1]))
            b = np.searchsorted(edges, vals[tr])
            c = np.bincount(b, minlength=len(edges) + 1)
            p = (np.bincount(b, weights=yt, minlength=len(c)) + 50 * yt.mean()) / (
                c + 50
            )
            parent = p[np.searchsorted(edges, vals[va])]
            count = np.bincount(keys[tr], minlength=len(uniq))[keys[va]]
            total = np.bincount(keys[tr], weights=yt, minlength=len(uniq))[keys[va]]
            out[va, 0] = (total + 100 * parent) / (count + 100)
            out[va, 1] = parent
        columns.append(out)
    return np.concatenate(columns, axis=1)


def trees(x, y, fit, val, k):
    num = list(x.select_dtypes(include="number").columns)
    cat = [c for c in x if c not in num]
    a = fold_features(x, fit, num, cat, True)
    learner = xgb.XGBClassifier(
        tree_method="hist",
        device=(
            "cuda:%d" % torch.cuda.current_device() if DEVICE == "cuda" else DEVICE
        ),
        max_depth=3,
        objective="binary:logistic",
        eval_metric="auc",
        max_bin=256,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=50,
        reg_lambda=10,
        learning_rate=0.03,
        n_estimators=XGB_ROUNDS,
        early_stopping_rounds=PATIENCE,
        random_state=311 + k,
    )
    learner.fit(a[fit], y[fit], eval_set=[(a[val], y[val])], verbose=False)
    vx = learner.predict_proba(a[val])[:, 1]
    tx = learner.predict_proba(a[len(y) :])[:, 1]
    print(
        "XGB 最佳轮数",
        learner.best_iteration + 1,
        "验证 AUC",
        auc(y[val], vx),
        flush=True,
    )
    del a, learner
    gc.collect()
    b = encodings(x, y, fit)
    gbm = lgb.LGBMClassifier(
        objective="binary",
        metric="auc",
        num_leaves=4,
        learning_rate=0.035,
        n_estimators=LGB_ROUNDS,
        min_child_samples=200,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.65,
        reg_lambda=3.0,
        random_state=521 + k,
        n_jobs=4,
        verbosity=-1,
        force_col_wise=True,
    )
    validation = (
        {"eval_X": b[val], "eval_y": y[val]}
        if "eval_X" in inspect.signature(gbm.fit).parameters
        else {"eval_set": [(b[val], y[val])]}
    )
    gbm.fit(
        b[fit],
        y[fit],
        **validation,
        callbacks=[lgb.early_stopping(PATIENCE, verbose=False, first_metric_only=True)],
    )
    vl = gbm.booster_.predict(b[val], num_iteration=gbm.best_iteration_)
    tl = gbm.booster_.predict(b[len(y) :], num_iteration=gbm.best_iteration_)
    print("LGB 最佳轮数", gbm.best_iteration_, "验证 AUC", auc(y[val], vl), flush=True)
    return np.column_stack([vx, vl]), np.column_stack([tx, tl])


# %% 从零训练字段生成模型

SPECS = {"A": (192, 4, 20, 4, 1507), "B": (256, 6, 20, 6, 3907)}


def portfolio(groups, columns, variant):
    width, layers, epochs, count, seed = SPECS[variant]
    rng = np.random.default_rng(seed)
    priority = [
        "engagement_score",
        "burnout_score",
        "manager_support_score",
        "work_life_balance_score",
        "overtime_hours_per_week",
        "performance_rating",
    ]
    first = [j for name in priority for j, col in enumerate(columns) if col == name]
    remaining = [j for j in range(len(columns)) if j not in first]
    order = first + remaining
    # A 前置 / 后置离职信号，B 把它们分散到不同位置。
    seq = [order, order[::-1]] if variant == "A" else []
    while len(seq) < count:
        seq.append(rng.permutation(len(columns)))
    return torch.tensor(
        [[t for f in row for t in groups[f]] for row in seq],
        device=DEVICE,
        dtype=torch.long,
    )


@torch.no_grad()
def detail_scores(model, data, perms, groups, prior):
    # 对齐到原字段顺序后保留逐字段对数似然比，避免只用总和丢掉信息。
    model.eval()
    inverse = perms.argsort(1)
    aggregate = torch.zeros((data.shape[1], len(groups)), device=DEVICE)
    for j, g in enumerate(groups):
        aggregate[g, j] = 1.0
    output = []
    for batch in data.split(BATCH // 2):
        both = batch.repeat(2, 1)
        hypo = torch.arange(2, device=DEVICE).repeat_interleave(len(batch))
        details = []
        for perm, inv in zip(perms, inverse):
            with torch.autocast("cuda", enabled=DEVICE == "cuda", dtype=torch.float16):
                loss = model(both, perm.expand(len(both), -1), hypo)
            no, yes = loss.float().chunk(2)
            details.append((no - yes).index_select(1, inv))
        llr = torch.stack(details, dim=1)
        totals = llr.sum(2) + prior
        pieces = llr.mean(1) @ aggregate
        output.append(torch.cat([totals, pieces], 1).cpu())
    return torch.cat(output).numpy()


def specialize(x, y, fit, val, k, name):
    width, layers, epochs, count, seed = SPECS[name]
    a, groups = tokens(x, fit)
    data = torch.as_tensor(a, device=DEVICE, dtype=torch.long)
    rows = data[torch.as_tensor(fit, device=DEVICE)]
    labels = torch.as_tensor(y[fit], device=DEVICE, dtype=torch.long)
    perms = portfolio(groups, list(x.columns), name)
    model = init_model(data.size(1), seed + k, width, layers)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.02, fused=DEVICE == "cuda"
    )
    steps = (len(fit) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.001 if name == "A" else 0.0008,
        epochs=epochs,
        steps_per_epoch=steps,
        pct_start=0.1,
        div_factor=10,
        final_div_factor=100,
    )
    scale = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    for e in range(epochs):
        model.train()
        total = torch.zeros((), device=DEVICE)
        for idx in torch.randperm(len(fit), device=DEVICE).split(BATCH):
            order = perms[torch.randint(count, (len(idx),), device=DEVICE)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=DEVICE == "cuda", dtype=torch.float16):
                loss = model(rows[idx], order, labels[idx]).mean()
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale.step(opt)
            scale.update()
            schedule.step()
            total += loss.detach()
        avg = total.item() / steps
        if not np.isfinite(avg):
            raise FloatingPointError(f"{name} fold {k} 损失异常")
        print(f"{name} fold {k} epoch {e + 1}/{epochs} loss {avg:.5f}", flush=True)
    prior = logit(y[fit].mean())
    return (
        detail_scores(
            model, data[torch.as_tensor(val, device=DEVICE)], perms, groups, prior
        ),
        detail_scores(model, data[len(y) :], perms, groups, prior),
    )
