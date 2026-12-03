"""Configuration loading (YAML) with CLI helpers shared by all commands."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Optional

import yaml

from src.utils import REPO_ROOT, resolve_path

DEFAULT_CONFIG = "configs/default.yaml"
SMOKE_CONFIG = "configs/smoke.yaml"
SUPPORTED_LANGUAGES = ("hi", "mr", "ta", "bn")
LANGUAGE_NAMES = {"hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "bn": "Bengali"}


def load_config(path: Optional[str] = None, smoke: bool = False) -> dict:
    """Load a YAML config. `smoke=True` selects configs/smoke.yaml."""
    if path is None:
        path = SMOKE_CONFIG if smoke else DEFAULT_CONFIG
    p = resolve_path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(p)
    cfg.setdefault("seed", 42)
    cfg.setdefault("languages", list(SUPPORTED_LANGUAGES))
    for lang in cfg["languages"]:
        if lang not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language '{lang}'. Supported: {SUPPORTED_LANGUAGES}")
    return cfg


def apply_workdir(cfg: dict, workdir) -> dict:
    """Re-root every output directory under `workdir` (used by tests / sandboxes)."""
    cfg = copy.deepcopy(cfg)
    workdir = Path(workdir)
    for key, val in cfg["paths"].items():
        cfg["paths"][key] = str(workdir / val)
    # the stand-in tokenizer path must follow the models dir
    for entry in cfg.get("evaluation", {}).get("tokenizers", []):
        if entry.get("standin"):
            entry["checkpoint"] = str(Path(cfg["paths"]["models_dir"]) / cfg["standin"]["dir_name"])
    return cfg


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help=f"YAML config (default: {DEFAULT_CONFIG})")
    p.add_argument("--smoke-test", action="store_true",
                   help=f"use {SMOKE_CONFIG}: tiny sample corpus, no downloads")
    p.add_argument("--language", nargs="+", default=None, choices=SUPPORTED_LANGUAGES,
                   help="restrict to these language codes")
    p.add_argument("--max-samples", type=int, default=None, help="limit number of lines/examples")
    p.add_argument("--batch-size", type=int, default=None, help="batch size for tokenization")
    p.add_argument("--output", default=None, help="output directory (meaning depends on the command)")
    p.add_argument("--workdir", default=None, help="re-root all output dirs under this directory")


def config_from_args(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config, smoke=args.smoke_test)
    if args.language:
        cfg["languages"] = list(args.language)
    if args.workdir:
        cfg = apply_workdir(cfg, args.workdir)
    return cfg


def dir_of(cfg: dict, key: str) -> Path:
    return resolve_path(cfg["paths"][key])
