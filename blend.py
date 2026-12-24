"""Combine standalone model submissions from the repository root."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def read_predictions(path, ids, folds=None):
    frame = pd.read_csv(path, dtype={"id": str}).set_index("id", verify_integrity=True)
    if not ids.is_unique or ids.isna().any() or len(frame) != len(ids) or not ids.isin(frame.index).all():
        raise ValueError(f"{path}: IDs differ from the official data")
    frame = frame.loc[ids]
    if folds is not None and not np.array_equal(frame["fold"], folds):
        raise ValueError(f"{path}: expected the original five folds with seed 42")
    values = frame["pred" if folds is not None else "attrition"].to_numpy(float)
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError(f"{path}: invalid probability")
    return values


def choose_weights(dirs):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    train = pd.read_csv("data/train.csv", usecols=["id", "attrition"], dtype={"id": str})
    y = train["attrition"].map({"Yes": 1, "No": 0}).to_numpy(int)
    folds = np.empty(len(y), dtype=int)
    for k, (_, idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train, y)):
        folds[idx] = k
    oof = np.column_stack([read_predictions(d / "oof.csv", train.id, folds) for d in dirs])

    # Singles come first, so a tie never forces an unnecessary blend.
    singles = np.eye(len(dirs))
    equal = np.full(len(dirs), 1 / len(dirs))
    grid = [np.array(w) / 10 for w in product(range(10), repeat=len(dirs)) if sum(w) == 10]
    candidates = np.vstack([singles, equal, *grid])
    scores = [roc_auc_score(y, oof @ w) for w in candidates]
    best = int(np.argmax(scores))
    for d, score in zip(dirs, scores):
        print(f"{d.name} OOF AUC: {score:.7f}")
    print(f"Selected OOF AUC: {scores[best]:.7f}")
    return candidates[best]


def main():
    dirs = [Path("artifacts") / name for name in ("mlp", "lgbm", "xgb")]
    dirs = [d for d in dirs if (d / "test.csv").is_file()]
    if not dirs:
        raise SystemExit("No test.csv found in artifacts/{mlp,lgbm,xgb}/")

    sample = pd.read_csv("data/sample_submission.csv", dtype={"id": str})
    preds = np.column_stack([read_predictions(d / "test.csv", sample.id) for d in dirs])
    weights = choose_weights(dirs) if len(dirs) > 1 else np.ones(1)
    output = Path("submissions/final.csv")
    output.parent.mkdir(exist_ok=True)
    sample["attrition"] = np.clip(preds @ weights, 0, 1)
    sample.to_csv(output, index=False)
    print(output, {d.name: round(float(w), 4) for d, w in zip(dirs, weights)})


if __name__ == "__main__":
    main()
