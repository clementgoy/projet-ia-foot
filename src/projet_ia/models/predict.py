from pathlib import Path

import lightgbm as lgb
import pandas as pd
from loguru import logger

from ..config import config as cfg


def main():
    features_path = Path(cfg.paths.processed) / "features.parquet"
    if not features_path.exists():
        logger.error("Lance d'abord `python -m src.projet_ia.features.build_features`.")
        return

    df = pd.read_parquet(features_path)
    x = df.drop(columns=[cfg.target, cfg.aux_target], errors="ignore")
    y = df.get(cfg.target)

    model = lgb.LGBMClassifier(**cfg.model.params)
    if y is not None:
        model.fit(x, y)

    test_path = Path(cfg.paths.processed) / "features_test.parquet"
    if not test_path.exists():
        logger.error("Place `features_test.parquet` dans data/processed/ pour prédire.")
        return

    test = pd.read_parquet(test_path)
    proba = model.predict_proba(test)
    sub = pd.DataFrame(proba, columns=["HOME_WINS", "DRAW", "AWAY_WINS"])

    out = Path(cfg.inference.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    logger.info(f"Predictions écrites: {out}")
