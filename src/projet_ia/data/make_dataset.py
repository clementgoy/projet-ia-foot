from pathlib import Path

import pandas as pd
from loguru import logger

from ..config import config as cfg

RAW = Path(cfg.paths.raw)
PROC = Path(cfg.paths.processed)


def main():
    PROC.mkdir(parents=True, exist_ok=True)

    th_path = RAW / "train_home_team.csv"
    ta_path = RAW / "train_away_team.csv"
    ph_path = RAW / "train_home_player.csv"
    pa_path = RAW / "train_away_player.csv"
    y_path = RAW / "Y_train.csv"
    ys_path = RAW / "Y_train_supp.csv"

    missing = [p.name for p in [th_path, ta_path, ph_path, pa_path, y_path] if not p.exists()]
    if missing:
        logger.error(f"Fichiers manquants dans data/raw/: {missing}")
        pd.DataFrame({"ID": []}).to_parquet(PROC / "train_ready.parquet", index=False)
        return

    # Chargement
    th = pd.read_csv(th_path)
    ta = pd.read_csv(ta_path)
    ph = pd.read_csv(ph_path)
    pa = pd.read_csv(pa_path)
    y = pd.read_csv(y_path)  # colonnes attendues: ID, HOME_WINS, DRAW, AWAY_WINS

    # y_train_supp -> GOAL_DIFF_HOME_AWAY
    ys = pd.read_csv(ys_path) if ys_path.exists() else pd.DataFrame({"ID": []})

    # Agrégations joueurs sur ID
    agg_ph = ph.groupby("ID").mean(numeric_only=True).add_prefix("player_home_").reset_index()
    agg_pa = pa.groupby("ID").mean(numeric_only=True).add_prefix("player_away_").reset_index()

    # Merge TEAM + PLAYER + labels
    df = (
        th.merge(ta, on="ID", suffixes=("_HOME", "_AWAY"))
        .merge(agg_ph, on="ID", how="left")
        .merge(agg_pa, on="ID", how="left")
        .merge(y, on="ID", how="left")
    )

    if "GOAL_DIFF_HOME_AWAY" in ys.columns:
        df = df.merge(ys[["ID", "GOAL_DIFF_HOME_AWAY"]], on="ID", how="left")

    # On retire les identifiants absents en test (pas de fuite)
    forbidden = ["LEAGUE", "TEAM_NAME", "PLAYER_NAME"]
    df = df.drop(columns=[c for c in forbidden if c in df.columns], errors="ignore")

    logger.info(f"train_ready shape: {df.shape}")
    (PROC / "train_ready.parquet").parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROC / "train_ready.parquet", index=False)


if __name__ == "__main__":
    main()
