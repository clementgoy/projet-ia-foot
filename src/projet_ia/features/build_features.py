from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from ..config import config as cfg

NUM_TOL = 1  # nb min de valeurs numériques non nulles pour garder une feature


def _home_away_diffs(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = {}

    # on évite d'opérer sur des colonnes cibles / id
    cols_to_exclude = {cfg.target, getattr(cfg, "aux_target", None), "ID", None}

    for col in df.columns:
        if not col.endswith("_HOME"):
            continue

        away_col = col.replace("_HOME", "_AWAY")
        if away_col not in df.columns:
            continue
        if col in cols_to_exclude or away_col in cols_to_exclude:
            continue

        base = col.replace("_HOME", "")

        # conversion prudente en numérique
        h = pd.to_numeric(df[col], errors="coerce")
        a = pd.to_numeric(df[away_col], errors="coerce")

        # si quasiment rien n'est numérique, on saute
        if (h.notna().sum() < NUM_TOL) or (a.notna().sum() < NUM_TOL):
            logger.debug(f"skip non-numeric pair: {col} / {away_col}")
            continue

        # delta
        new_cols[f"delta_{base}"] = h - a

        # ratio (évite division par 0)
        denom = a.replace(0, np.nan)
        new_cols[f"ratio_{base}"] = h / denom

    out = df.assign(**new_cols)
    # nettoie les +/-inf créés par des divisions, garde en NaN
    out = out.replace([np.inf, -np.inf], np.nan)
    logger.info(
        f"Generated {sum(k.startswith('delta_') for k in new_cols)} delta_*, "
        f"{sum(k.startswith('ratio_') for k in new_cols)} ratio_* columns."
    )
    return out


def main():
    src = Path(cfg.paths.processed) / "train_ready.parquet"
    dst = Path(cfg.paths.processed) / "features.parquet"
    if not src.exists():
        logger.error(
            f"Fichier introuvable: {src}. Lance d'abord `python -m src.projet_ia.data.make_dataset`."
        )
        return

    df = pd.read_parquet(src)
    if df.empty:
        logger.warning("Dataset vide: aucune feature générée.")
        df.to_parquet(dst, index=False)
        return

    df = _home_away_diffs(df)
    df.to_parquet(dst, index=False)
    logger.info(f"Features saved: {dst}")


if __name__ == "__main__":
    main()
