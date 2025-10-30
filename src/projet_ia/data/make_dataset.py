from pathlib import Path

import pandas as pd
from loguru import logger

from ..config import config as cfg


def main():
    raw = Path(cfg.paths.raw)
    processed = Path(cfg.paths.processed)
    processed.mkdir(parents=True, exist_ok=True)

    # TODO: adapter les noms réels des fichiers d'entrée
    team_file = raw / "team_stats.csv"
    player_file = raw / "player_stats.csv"
    if not team_file.exists() or not player_file.exists():
        logger.warning(
            "Place tes fichiers bruts: data/raw/team_stats.csv et data/raw/player_stats.csv"
        )
        # crée un exemple vide pour la pipeline
        pd.DataFrame({"ID": []}).to_parquet(processed / "train_ready.parquet", index=False)
        return

    df_team = pd.read_csv(team_file)
    df_player = pd.read_csv(player_file)

    agg = df_player.groupby("ID").agg(["mean", "std"])
    agg.columns = [f"player_{c[0]}_{c[1]}" for c in agg.columns]
    agg = agg.reset_index()

    df = df_team.merge(agg, on="ID", how="left")
    logger.info(f"Dataset shape: {df.shape}")
    df.to_parquet(processed / "train_ready.parquet", index=False)


if __name__ == "__main__":
    main()
