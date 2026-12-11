"""Project-wide config helpers. The corridor section is parsed by sensor_corridor itself."""
from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np

from .sensor_corridor import CorridorConfig


def load_config(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def corridor_from_config(cfg: Dict[str, Any]) -> CorridorConfig:
    return CorridorConfig.from_dict(cfg["corridor"])


def seed_everything(seed: int) -> None:
    """Seed python / numpy / torch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
