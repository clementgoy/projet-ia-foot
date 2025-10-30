from dataclasses import dataclass


@dataclass(frozen=True)
class Columns:
    id_col: str = "ID"
    target_col: str = "RESULT"  # HOME_WINS/DRAW/AWAY_WINS
    aux_target_col: str = "GOAL_DIFF_HOME_AWAY"
