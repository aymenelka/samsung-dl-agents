"""Shared helpers: configuration loading, paths, seeds, logging."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_frozen_section(frozen: dict, path: Path | str = CONFIG_PATH) -> None:
    """Replace only the trailing `frozen:` section of config.yaml (keeps all comments)."""
    text = Path(path).read_text(encoding="utf-8")
    head = text[: text.index("\nfrozen:") + 1]
    block = yaml.safe_dump({"frozen": frozen}, sort_keys=False, allow_unicode=True)
    Path(path).write_text(head + block, encoding="utf-8")


def config_version(cfg: dict) -> str:
    """Short hash of the configuration, stored in every ledger block."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def path(rel: str | Path) -> Path:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # torch is optional for some scripts
        pass


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger
