"""Loads sentinel/config/sentinel.yaml (every (dev)/(fixed) constant lives there, plan §8.8)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent
SENTINEL_YAML = CONFIG_DIR / "sentinel.yaml"
FREEZE_JSON = CONFIG_DIR / "FREEZE_M4.json"


@lru_cache(maxsize=1)
def load() -> dict:
    return yaml.safe_load(SENTINEL_YAML.read_text(encoding="utf-8"))


def sha256() -> str:
    return hashlib.sha256(SENTINEL_YAML.read_bytes()).hexdigest()
