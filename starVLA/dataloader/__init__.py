import json
from pathlib import Path
from accelerate.logging import get_logger
import numpy as np
import torch.distributed as dist
from torch.utils.data import DataLoader

logger = get_logger(__name__)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _to_json_compatible(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_json_compatible(sub_value) for key, sub_value in value.items()}
    if isinstance(value, list):
        return [_to_json_compatible(item) for item in value]
    return value


def save_dataset_statistics(dataset_statistics, run_dir):
    out_path = Path(run_dir) / "dataset_statistics.json"
    with open(out_path, "w") as f_json:
        json.dump(_to_json_compatible(dataset_statistics), f_json, indent=2)
    logger.info(f"Saved dataset statistics file at path {out_path}")


def build_dataloader(cfg, dataset_py="lerobot_datasets", statistics_output_dir=None):
    if dataset_py != "lerobot_datasets":
        raise ValueError(f"Unsupported dataset_py={dataset_py!r}; expected 'lerobot_datasets'.")
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset, collate_fn

    vla_dataset_cfg = cfg.datasets.vla_data
    training_seed = int(getattr(cfg, "seed", 42))
    data_seed = int(getattr(vla_dataset_cfg, "data_seed", training_seed))

    vla_dataset = get_vla_dataset(data_cfg=vla_dataset_cfg, seed=data_seed)
    num_workers = int(getattr(vla_dataset_cfg, "num_workers", 4))
    prefetch_factor = int(getattr(vla_dataset_cfg, "prefetch_factor", 2))
    pin_memory = _as_bool(getattr(vla_dataset_cfg, "pin_memory", False), default=False)
    dataloader_timeout = int(getattr(vla_dataset_cfg, "dataloader_timeout", 0))
    if num_workers == 0:
        dataloader_timeout = 0

    dataloader_kwargs = {
        "batch_size": vla_dataset_cfg.per_device_batch_size,
        "collate_fn": collate_fn,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "pin_memory": pin_memory,
        "timeout": dataloader_timeout,
    }
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = prefetch_factor

    vla_train_dataloader = DataLoader(vla_dataset, **dataloader_kwargs)
    if (not dist.is_initialized()) or dist.get_rank() == 0:
        output_dir = Path(statistics_output_dir or cfg.output_dir)
        vla_dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")
    return vla_train_dataloader
