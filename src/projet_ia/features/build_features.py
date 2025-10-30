from pathlib import Path

import pandas as pd
from loguru import logger

from ..config import config as cfg


def _home_away_diffs(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = {}
    for col in df.columns:
        if col.endswith("_HOME"):
            away_col = col.replace("_HOME", "_AWAY")
            if away_col in df.columns:
                base = col.replace("_HOME", "")
                new_cols[f"delta_{base}"] = df[col] - df[away_col]
                denom = df[away_col].replace(0, pd.NA)
                new_cols[f"ratio_{base}"] = df[col] / denom
    return df.assign(**new_cols)


def main():
    src = Path(cfg.paths.processed) / "train_ready.parquet"
    dst = Path(cfg.paths.processed) / "features.parquet"
    if not src.exists():
        logger.error(f"Fichier introuvable: {src}. Lance d'abord `make data`.")
        return
    df = pd.read_parquet(src)
    if not df.empty:
        df = _home_away_diffs(df)
    df.to_parquet(dst, index=False)
    logger.info(f"Features saved: {dst}")


if __name__ == "__main__":
    main()
