from __future__ import annotations
from pathlib import Path
import hashlib
import json
import yaml


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def flatten_config(pipeline, material=None, scenarios=None):
    cfg = dict(pipeline.get("pipeline", {}))
    cfg.update(pipeline.get("load", {}))
    cfg.update(pipeline.get("simulation", {}))
    cfg.update(pipeline.get("real_gas", {}))
    cfg.update(pipeline.get("friction", {}))
    cfg.setdefault("z", 1.0)
    cfg.setdefault("dzdp", 0.0)
    return cfg


def load_baseline():
    root = package_root()
    p = load_yaml(root / "config" / "baseline_pipeline.yaml")
    mat = load_yaml(root / "config" / "material_params.yaml")
    sc = load_yaml(root / "config" / "scenarios.yaml")
    return flatten_config(p, mat, sc), mat, sc


def ensure_dirs():
    root = package_root()
    (root / "figures").mkdir(exist_ok=True)
    (root / "outputs").mkdir(exist_ok=True)
    return root / "figures", root / "outputs"


def configuration_hash() -> str:
    root = package_root()
    h = hashlib.sha256()
    for rel in ["config/baseline_pipeline.yaml", "config/material_params.yaml", "config/scenarios.yaml", "config/sample_real_gas_table.csv"]:
        p = root / rel
        if p.exists():
            h.update(rel.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
