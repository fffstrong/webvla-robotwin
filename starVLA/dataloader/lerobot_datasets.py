from pathlib import Path
import copy
import torch.distributed as dist

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from starVLA.dataloader.gr00t_lerobot.registry import (
    ROBOT_TYPE_CONFIG_MAP,
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
    DATASET_NAMED_MIXTURES,
    EmbodimentTag,
)


def _is_main_process() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _make_hashable(value):
    if isinstance(value, dict):
        return tuple(sorted((key, _make_hashable(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple, set)):
        return tuple(_make_hashable(item) for item in value)
    return value


def collate_fn(batch):
    return batch


def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
    dataset_options: dict | None = None,
) -> LeRobotSingleDataset:
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = Path(data_root_dir) / data_name
    embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(robot_type, EmbodimentTag.NEW_EMBODIMENT)

    effective_data_cfg = data_cfg
    if dataset_options:
        effective_data_cfg = copy.deepcopy(data_cfg) if data_cfg is not None else {}
        for key, value in dataset_options.items():
            if key == "data_cfg_overrides":
                effective_data_cfg.update(value)
                continue
            effective_data_cfg[f"dataset_{key}"] = value

    video_backend = effective_data_cfg.get("video_backend", "decord") if effective_data_cfg else "torchvision_av"
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend,
        delete_pause_frame=delete_pause_frame,
        data_cfg=effective_data_cfg,
    )


def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    balance_dataset_weights = _as_bool(
        data_cfg.get("balance_dataset_weights", balance_dataset_weights),
        default=balance_dataset_weights,
    )
    balance_trajectory_weights = _as_bool(
        data_cfg.get("balance_trajectory_weights", balance_trajectory_weights),
        default=balance_trajectory_weights,
    )
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for mixture_item in mixture_spec:
        if len(mixture_item) == 3:
            d_name, d_weight, robot_type = mixture_item
            dataset_options = None
        elif len(mixture_item) == 4:
            d_name, d_weight, robot_type, dataset_options = mixture_item
        else:
            raise ValueError(f"Invalid mixture item: {mixture_item}")
        dataset_key = (d_name, robot_type, _make_hashable(dataset_options or {}))
        if dataset_key in included_datasets:
            continue
        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type, dataset_options))

    dataset_mixture = [
        (
            make_LeRobotSingleDataset(
                Path(data_root_dir),
                d_name,
                robot_type,
                delete_pause_frame=delete_pause_frame,
                data_cfg=data_cfg,
                dataset_options=dataset_options,
            ),
            d_weight,
        )
        for d_name, d_weight, robot_type, dataset_options in filtered_mixture_spec
    ]

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )
