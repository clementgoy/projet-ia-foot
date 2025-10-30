from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from ..config import config as cfg


def _get_cv(y, groups):
    if cfg.cv.method == "groupkfold":
        return list(GroupKFold(n_splits=cfg.cv.n_splits).split(y, y, groups))
    return list(
        StratifiedKFold(
            n_splits=cfg.cv.n_splits, shuffle=True, random_state=cfg.cv.random_state
        ).split(y, y)
    )


def main():
    feats_path = Path(cfg.paths.processed) / "features.parquet"
    if not feats_path.exists():
        logger.error(f"{feats_path} manquant. Lance `make features`.")
        return
    df = pd.read_parquet(feats_path)
    if df.empty:
        logger.warning("Dataset vide (place les CSV bruts et relance).")
        return
    y = df[cfg.target]
    x = df.drop(columns=[cfg.target, cfg.aux_target], errors="ignore")
    groups = df[cfg.cv.group_col] if cfg.cv.group_col in df.columns else None

    folds = _get_cv(y, groups) if groups is not None else _get_cv(y, None)
    oof = np.zeros((len(df), 3))
    scores = []

    for i, (tr, va) in enumerate(folds, 1):
        model = lgb.LGBMClassifier(**cfg.model.params)
        model.fit(
            x.iloc[tr],
            y.iloc[tr],
            eval_set=[(x.iloc[va], y.iloc[va])],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(100)],
        )
        proba = model.predict_proba(x.iloc[va])
        oof[va] = proba
        preds = proba.argmax(1)
        # mapping au cas où y est texte
        mapping = {"HOME_WINS": 0, "DRAW": 1, "AWAY_WINS": 2}
        if y.dtype == object:
            y_enc = y.iloc[va].map(mapping)
            acc = accuracy_score(y_enc, preds)
        else:
            acc = accuracy_score(y.iloc[va], preds)
        scores.append(acc)
        logger.info(f"Fold {i}: accuracy={acc:.4f}")

    logger.info(f"CV mean acc={np.mean(scores):.4f} ± {np.std(scores):.4f}")
    runs = Path(cfg.paths.runs)
    runs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold_acc": scores}).to_csv(runs / "cv_scores.csv", index=False)


if __name__ == "__main__":
    main()
