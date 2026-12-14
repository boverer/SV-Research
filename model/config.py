"""Load project YAML and resolve paths relative to their declaring file."""

from pathlib import Path

import yaml

EXPERIMENTS = Path(__file__).resolve().parent / "experiments"


def read_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return data


def config_path(config: Path, value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing path in {config}")
    return (config.resolve().parent / value).resolve()


def experiment_path(config: Path, value: str) -> Path:
    path = config_path(config, value)
    if path == EXPERIMENTS or not path.is_relative_to(EXPERIMENTS):
        raise ValueError(f"Experiment output must be below {EXPERIMENTS}")
    return path
