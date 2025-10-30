from types import SimpleNamespace

import yaml


def _load_yaml(path: str):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_cfg = _load_yaml("src/projet_ia/config/config.yaml")
# simple dot-access
config = SimpleNamespace(
    **{
        **_cfg,
        "paths": SimpleNamespace(**_cfg["paths"]),
        "cv": SimpleNamespace(**_cfg["cv"]),
        "inference": SimpleNamespace(**_cfg["inference"]),
        "model": SimpleNamespace(
            name=_cfg["model"], params=_load_yaml(f"src/projet_ia/config/{_cfg['model']}")["params"]
        ),
    }
)
