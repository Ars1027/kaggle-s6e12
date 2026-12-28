"""Rebuild only the frozen V7_add stack. Run python -m solution.reproduce."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from blend import read_predictions

from . import field, value
from . import trees_and_orders as trees


def inputs():
    train, test, sample = [
        pd.read_csv(Path("data") / f"{name}.csv", dtype={"id": str})
        for name in ("train", "test", "sample_submission")
    ]
    y = train.pop("attrition").map({"Yes": 1, "No": 0}).to_numpy(np.int64)
    ids = train.pop("id")
    test = test.set_index("id", verify_integrity=True).loc[sample.id, train.columns]
    x = pd.concat([train, test], ignore_index=True)
    fold = np.empty(len(y), np.int8)
    splitter = StratifiedKFold(5, shuffle=True, random_state=42)
    for k, (_, val) in enumerate(splitter.split(ids, y)):
        fold[val] = k
    root = Path("artifacts")
    mlp = root / "round2/mlp"
    dirs = [mlp if mlp.exists() else root / "mlp", root / "lgbm", root / "xgb"]
    z = np.column_stack([read_predictions(d / "oof.csv", ids, fold) for d in dirs])
    u = np.column_stack([read_predictions(d / "test.csv", sample.id) for d in dirs])
    return x, y, sample, fold, z, u


def base_fold(x, y, fit, val, k, count):
    # The five-fold control encoding is the original V6 ValueNet.
    focus = f"focus{count}"
    matrices = value.value_matrices(x, y, fit, val, k, ("control10", focus))
    control = value.train_one(matrices.pop("control10"), y, fit, val, k)
    focused = value.train_one(matrices.pop("focus"), y, fit, val, k)
    if count == 10:
        return [control, focused]

    blocks = [trees.trees(x, y, fit, val, k)]
    # V4 uses 907+k. The shared generator converts a child index to its parent.
    blocks.append(field.generative(x, y, fit, val, 2 * k, 907))
    for name in ("B", "A"):
        n = trees.SPECS[name][3]
        v, t = trees.specialize(x, y, fit, val, k, name)
        blocks.append((v[:, :n], t[:, :n]))
    return [*blocks, control, value.sequence_job(x, y, fit, val, k)[:2], focused]


def crossfit(x, y, folds):
    count = len(np.unique(folds))
    oof, test = [], []
    for k in range(count):
        print(f"Base models {count} folds, fold {k}", flush=True)
        fit, val = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        for i, (v, t) in enumerate(base_fold(x, y, fit, val, k, count)):
            if k == 0:
                oof.append(np.empty((len(y), *v.shape[1:]), dtype=v.dtype))
                test.append(np.zeros(t.shape))
            oof[i][val] = v
            test[i] += t / count
    if count == 5:
        for parts in (oof, test):
            # Average B and A over their fixed orders after averaging test folds.
            for i in (2, 3):
                parts[i] = parts[i].mean(axis=1)
    return np.column_stack(oof), np.column_stack(test)


def stack(team, five, ten, seeds):
    def logits(p):
        return logit(np.clip(p, 1e-7, 1 - 1e-7))

    return np.column_stack(
        [
            logits(team),
            logits(five[:, :4]),
            five[:, 4:],
            ten,
            logits(np.mean(seeds, axis=0)),
        ]
    )


def main():
    x, y, sample, fold, team, team_test = inputs()
    if field.DEVICE != "cuda" and len(y) > 100000:
        raise RuntimeError("Full retraining requires CUDA")
    fine = field.subdivide(y, fold)
    five, five_test = crossfit(x, y, fold)
    ten, ten_test = crossfit(x, y, fine)
    root = Path("artifacts/replay")
    runs = [field.run_seed(x, y, fine, s, root, root) for s in field.SEEDS]
    z = stack(team, five, ten, [v for v, _ in runs])
    u = stack(team_test, five_test, ten_test, [t for _, t in runs])
    assert z.shape == (len(y), 16) and u.shape == (len(sample), 16)
    cv, pred = field.meta(z, u, y, fold, 100)
    path = Path("submissions/replay/final.csv")
    path.parent.mkdir(exist_ok=True, parents=True)
    sample.assign(attrition=pred).to_csv(path, index=False)
    print(f"V7_add OOF AUC {roc_auc_score(y, cv):.8f} | {path} | {len(pred)} rows")


if __name__ == "__main__":
    main()
