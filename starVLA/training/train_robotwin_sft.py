"""Supervised fine-tuning entrypoint on RoboTwin 2.0 demo_clean (2,500 episodes across 50 tasks)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import torch
from omegaconf import OmegaConf

from starVLA.training import train_starvla as trainer
from starVLA.training.visual_domain_rand import install_domain_randomization


def load_strict_pretrained_weights(model, checkpoint_path, reload_modules=None, **options):
    """Load pre-SFT base checkpoint strictly with mmap=True to minimize host RAM footprint."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[SFT] Strictly loaded {len(state)} tensors from {checkpoint_path}", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboTwin 2.0 Clean SFT Trainer")
    parser.add_argument("--config_yaml", type=str, required=True, help="Path to SFT YAML configuration")
    parser.add_argument("--pretrained_checkpoint", type=str, default=None, help="Override trainer.pretrained_checkpoint")
    parser.add_argument("--data_root_dir", type=str, default=None, help="Override datasets.vla_data.data_root_dir")
    parser.add_argument("--data_mix", type=str, default=None, help="Override datasets.vla_data.data_mix")
    parser.add_argument("--run_root_dir", type=str, default=None, help="Override run_root_dir")
    parser.add_argument("--run_id", type=str, default=None, help="Override run_id")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Override trainer.max_train_steps")
    parser.add_argument("--save_interval", type=int, default=None, help="Override trainer.save_interval")
    parser.add_argument("--per_device_batch_size", type=int, default=None, help="Override datasets.vla_data.per_device_batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override training seed")
    args, extra = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    cfg.config_yaml = str(Path(args.config_yaml).resolve())
    if args.pretrained_checkpoint is not None:
        cfg.trainer.pretrained_checkpoint = args.pretrained_checkpoint
    if args.data_root_dir is not None:
        cfg.datasets.vla_data.data_root_dir = args.data_root_dir
    if args.data_mix is not None:
        cfg.datasets.vla_data.data_mix = args.data_mix
    if args.run_root_dir is not None:
        cfg.run_root_dir = args.run_root_dir
    if args.run_id is not None:
        cfg.run_id = args.run_id
    if args.max_train_steps is not None:
        cfg.trainer.max_train_steps = int(args.max_train_steps)
    if args.save_interval is not None:
        cfg.trainer.save_interval = int(args.save_interval)
    if args.per_device_batch_size is not None:
        cfg.datasets.vla_data.per_device_batch_size = int(args.per_device_batch_size)
    if args.seed is not None:
        cfg.seed = int(args.seed)

    dotlist = []
    idx = 0
    while idx < len(extra):
        tok = extra[idx]
        if tok.startswith("--") and "=" in tok:
            dotlist.append(tok[2:])
            idx += 1
        elif tok.startswith("--") and idx + 1 < len(extra) and not extra[idx + 1].startswith("--"):
            dotlist.append(f"{tok[2:]}={extra[idx + 1]}")
            idx += 2
        elif "=" in tok and not tok.startswith("-"):
            dotlist.append(tok)
            idx += 1
        else:
            raise ValueError(f"Unrecognized override argument: {tok}")
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))

    os.environ.setdefault("ROBOTWIN_QPOS_NORMALIZATION_MODE", str(cfg.datasets.vla_data.qpos_normalization_mode))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    if cfg.trainer.get("pretrained_checkpoint"):
        cfg.framework.web_vla.skip_vlm_pretrained_weights = True
        trainer.VLATrainer.load_pretrained_backbones = staticmethod(load_strict_pretrained_weights)

    rank = int(os.environ.get("RANK", "0"))
    install_domain_randomization(cfg, rank=rank)
    if rank == 0 and getattr(cfg.framework, "image_augmentation", {}).get("enabled", False):
        print("[SFT] Visual domain randomization enabled for training observations.", flush=True)

    trainer.main(cfg)


if __name__ == "__main__":
    main()
