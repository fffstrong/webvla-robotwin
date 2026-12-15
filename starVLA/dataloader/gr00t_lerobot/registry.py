"""Centralized registry merging RoboTwin data configs from examples/Robotwin/train_files/data_registry/."""
from __future__ import annotations

import importlib.util
import logging
import re
import sys
from pathlib import Path

from starVLA.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP as _BASE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import (
    ROBOT_TYPE_TO_EMBODIMENT_TAG as _BASE_EMBODIMENT_MAP,
    EmbodimentTag,  # noqa: F401
)
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES as _BASE_MIXTURES

logger = logging.getLogger(__name__)

ROBOT_TYPE_CONFIG_MAP: dict = dict(_BASE_CONFIG_MAP)
ROBOT_TYPE_TO_EMBODIMENT_TAG: dict = dict(_BASE_EMBODIMENT_MAP)
DATASET_NAMED_MIXTURES: dict = dict(_BASE_MIXTURES)

_ROBOTWIN_CLEAN_TASK_MIX_RE = re.compile(
    r"^robotwin_clean_(?P<task>[A-Za-z0-9_]+)_50(?P<variant>_web_vla)?$"
)


class _DynamicMixtureDict(dict):
    def __missing__(self, key):
        if isinstance(key, str):
            match = _ROBOTWIN_CLEAN_TASK_MIX_RE.match(key)
            if match:
                task = match.group("task")
                mixture = [(f"Clean/{task}", 1.0, "robotwin50_web_vla")]
                self[key] = mixture
                return mixture
        raise KeyError(key)


DATASET_NAMED_MIXTURES = _DynamicMixtureDict(DATASET_NAMED_MIXTURES)
_REGISTRY_DIR_NAME = "data_registry"
_DISCOVERED = False


def _find_registry_dirs() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[3]
    examples_dir = repo_root / "examples"
    if not examples_dir.is_dir():
        return []
    dirs: list[Path] = []
    for bench_dir in sorted(examples_dir.iterdir()):
        registry_dir = bench_dir / "train_files" / _REGISTRY_DIR_NAME
        if registry_dir.is_dir():
            dirs.append(registry_dir)
    return dirs


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def discover_and_merge() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    _DISCOVERED = True

    for registry_dir in _find_registry_dirs():
        bench_name = registry_dir.parents[1].name
        cfg_file = registry_dir / "data_config.py"
        if cfg_file.is_file():
            mod = _load_module_from_path(f"_data_registry_{bench_name}.data_config", cfg_file)
            if mod:
                if hasattr(mod, "ROBOT_TYPE_CONFIG_MAP"):
                    ROBOT_TYPE_CONFIG_MAP.update(mod.ROBOT_TYPE_CONFIG_MAP)
                if hasattr(mod, "ROBOT_TYPE_TO_EMBODIMENT_TAG"):
                    ROBOT_TYPE_TO_EMBODIMENT_TAG.update(mod.ROBOT_TYPE_TO_EMBODIMENT_TAG)
                if hasattr(mod, "DATASET_NAMED_MIXTURES"):
                    DATASET_NAMED_MIXTURES.update(mod.DATASET_NAMED_MIXTURES)


discover_and_merge()
