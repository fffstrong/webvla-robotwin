"""Read local checkpoint configuration and normalization statistics.

Used by RoboTwin clients and framework helpers without importing model/training
modules. Preserves OmegaConf interpolation and heterogeneous expert settings.
Input: read_mode_config(pretrained_checkpoint), a local .pt/.safetensors path.
Returns (configuration dict, statistics dict); requires OmegaConf and adjacent
config.yaml/dataset_statistics.json, plus config.full.yaml for hetero metadata.
Example: cfg, stats = read_mode_config(Path("run/final_model/pytorch_model.pt"))
This module performs metadata reads only; it never loads checkpoint weights.
"""
import json
import logging
import os
from pathlib import Path

from omegaconf import OmegaConf

overwatch = logging.getLogger(__name__)


def read_mode_config(pretrained_checkpoint):
    """
    Same as read_model_config (legacy duplicate kept for backward compatibility).

    Args:
        pretrained_checkpoint: Path to a .pt checkpoint file.

    Returns:
        tuple:
            vla_cfg (dict)
            norm_stats (dict)
    """
    if os.path.isfile(pretrained_checkpoint):
        overwatch.info(f"Loading from local checkpoint path `{(checkpoint_pt := Path(pretrained_checkpoint))}`")

        # [Validate] Checkpoint Path should look like
        # `.../<RUN_ID>/checkpoints/<CHECKPOINT_PATH>.pt|.safetensors`
        assert checkpoint_pt.suffix in {".pt", ".safetensors"}
        run_dir = checkpoint_pt.parents[1]

        # Get paths for `config.json`, `dataset_statistics.json` and pretrained checkpoint
        config_yaml, dataset_statistics_json = run_dir / "config.yaml", run_dir / "dataset_statistics.json"
        assert config_yaml.exists(), f"Missing `config.yaml` for `{run_dir = }`"
        assert dataset_statistics_json.exists(), f"Missing `dataset_statistics.json` for `{run_dir = }`"

        # Otherwise =>> try looking for a match on `model_id_or_path` on the HF Hub (`model_id_or_path`)
        # Load VLA Config (and corresponding base VLM `ModelConfig`) from `config.json`
        try:
            ocfg = OmegaConf.load(str(config_yaml))
            global_cfg = OmegaConf.to_container(ocfg, resolve=True)
        except Exception as e:
            overwatch.error(f"❌ Failed to load YAML config `{config_yaml}`: {e}")
            raise

        if global_cfg.get("datasets", {}).get("vla_data", {}).get("hetero_statistics_path"):
            # The compact training config omits resolved expert settings.
            full_cfg = OmegaConf.to_container(OmegaConf.load(str(run_dir / "config.full.yaml")), resolve=True)
            for key in ("robot_id", "action_expert_id", "num_action_experts"):
                global_cfg["framework"]["web_vla"][key] = full_cfg["framework"]["web_vla"][key]

        # Load Dataset Statistics for Action Denormalization
        with open(dataset_statistics_json, "r") as f:
            norm_stats = json.load(f)
    else:
        overwatch.error(f"❌ Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
        raise FileNotFoundError(f"Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
    return global_cfg, norm_stats
