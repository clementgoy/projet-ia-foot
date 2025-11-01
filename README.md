# Projet IA — Prédiction issue de match (HOME/DRAW/AWAY)

Pipeline propre, reproductible et validé par CI.

## Contexte
Prédire l’issue d’un match: `HOME_WINS`, `DRAW`, `AWAY_WINS`. Métrique d’éval: **accuracy**.
Aucune donnée externe. Label auxiliaire disponible: `GOAL_DIFF_HOME_AWAY`.

## Prérequis
- Python 3.11
- Windows/PowerShell ou Linux/macOS

## Installation rapide
```bash
git clone https://github.com/clementgoy/projet-ia-foot.git
cd projet-ia-foot
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -e ".[dev]"
pre-commit install
```

## Structure
- `data/` : **raw** (brut), **interim**, **processed**
- `src/projet_ia/` : code modulable (data → features → model → eval)
- `configs/` : configuration Hydra
- `experiments/` : artefacts de run

## Intégration Continue (CI)
Chaque push/PR déclenche la CI qui vérifie:
- Lint/format (ruff, black, isort)
- Tests (pytest)
Si la CI passe, le badge en haut du README est vert.

## Usage
1. Déposer les CSV bruts dans `data/raw/`.
2. `make data` → merge minimal & sauvegarde parquet
3. `make features` → features HOME–AWAY (delta/ratio)
4. `make train` → CV + scores
5. `make predict` → `experiments/runs/predictions.csv`
