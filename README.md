# Projet IA — Prédiction issue de match (HOME/DRAW/AWAY)

Pipeline propre, reproductible et validé par CI.

## Installation rapide
```bash
git clone https://github.com/<ton_orga>/projet-ia-foot.git
cd projet-ia-foot
make setup
```

## Structure
- `data/` : **raw** (brut), **interim**, **processed**
- `src/projet_ia/` : code modulable (data → features → model → eval)
- `configs/` : configuration Hydra
- `experiments/` : artefacts de run

## Usage
1. Déposer les CSV bruts dans `data/raw/`.
2. `make data` → merge minimal & sauvegarde parquet
3. `make features` → features HOME–AWAY (delta/ratio)
4. `make train` → CV + scores
5. `make predict` → `experiments/runs/predictions.csv`
