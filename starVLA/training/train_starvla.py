# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA’s trainer is built directly on native PyTorch + Accelerate + DeepSpeed, keeping the loop explicit and easy to hack.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if‑else chains).
"""

# Standard Library
import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist
import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler
from wandb.errors import CommError

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, normalize_dotlist_args

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


EVAL_CONFIG_KEYS = (
    "framework.name",
    "framework.action_model.action_dim",
    "framework.action_model.state_dim",
    "framework.action_model.future_action_window_size",
    "framework.action_model.action_horizon",
    "framework.web_vla.state_mode",
    "framework.web_vla.state_dropout",
    "framework.web_vla.condition_dropout_prob",
    "framework.web_vla.num_action_experts",
    "framework.web_vla.action_expert_id",
    "framework.web_vla.robot_id",
    "framework.web_vla.prompt_fps",
    "datasets.vla_data.data_mix",
    "datasets.vla_data.action_space",
    "datasets.vla_data.action_type",
    "datasets.vla_data.action_horizon",
    "datasets.vla_data.action_mode",
    "datasets.vla_data.qpos_normalization_mode",
    "datasets.vla_data.binary_gripper_threshold",
    "datasets.vla_data.include_state",
    "datasets.vla_data.use_web_vla_robotwin_slots",
    "datasets.vla_data.heterogeneous_action_slots",
)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def save_accessed_config_for_eval(config, filepath: Path) -> None:
    config.save_accessed_config(filepath, use_original_values=False)

    source_cfg = config.unwrap() if isinstance(config, AccessTrackedConfig) else config
    saved_cfg = OmegaConf.load(filepath)
    changed = False
    for key in EVAL_CONFIG_KEYS:
        value = OmegaConf.select(source_cfg, key, default=None)
        if value is None:
            continue
        OmegaConf.update(saved_cfg, key, value, merge=True)
        changed = True
    if changed:
        OmegaConf.save(saved_cfg, filepath, resolve=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir, statistics_output_dir=None) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(
        cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py,
        **({"statistics_output_dir": statistics_output_dir} if statistics_output_dir is not None else {}),
    )

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        if dist.get_backend() == "nccl" and accelerator.device.type == "cuda":
            dist.barrier(device_ids=[accelerator.local_process_index])
        else:
            dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    if True:
        lr_scheduler = get_scheduler(
            name=cfg.trainer.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=cfg.trainer.num_warmup_steps,
            num_training_steps=cfg.trainer.max_train_steps,
            scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
        )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.completed_steps = 0
        self._action_loss_sum = 0.0
        self._action_loss_count = 0
        self._action_eval_examples = None
        self.total_batch_size = self._calculate_total_batch_size()
        self.wandb_enabled = False
        self.rank_timing_log_interval = int(getattr(self.config.trainer, "rank_timing_log_interval", 0) or 0)
        self.slow_batch_threshold_s = float(getattr(self.config.trainer, "slow_batch_threshold_s", 0.0) or 0.0)
        self.log_rank_timing_details = _as_bool(
            getattr(self.config.trainer, "log_rank_timing_details", True),
            default=True,
        )

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        self._init_checkpointing()
        self._adjust_lr_scheduler_for_resume()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)



        self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
            self.accelerator,
            self.model,
            self.optimizer,
            self.vla_train_dataloader,
        )



        self._init_wandb()
        self._save_initial_configs()

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _calculate_epoch_progress(self) -> float:
        """Return dataset passes implied by completed optimizer steps.

        After distributed preparation, ``len(vla_train_dataloader)`` is the
        number of per-rank microbatches in one dataset pass.  One optimizer
        step consumes ``gradient_accumulation_steps`` such microbatches, so
        using completed optimizer steps directly under-counts epoch progress.
        """
        dataloader_length = len(self.vla_train_dataloader)
        if dataloader_length <= 0:
            return 0.0
        consumed_micro_steps = (
            self.completed_steps * self.accelerator.gradient_accumulation_steps
        )
        return consumed_micro_steps / dataloader_length

    def _init_wandb(self):
        """Initialize Weights & Biases."""
        if not self.accelerator.is_main_process:
            return

        trackers = self.config.get("trackers", None) if hasattr(self.config, "get") else None
        if isinstance(trackers, AccessTrackedConfig):
            trackers = trackers.to_dict(resolve=True)
        if trackers and "wandb" not in trackers:
            logger.info("W&B disabled because `wandb` is not listed in `trackers`.")
            return

        wandb_entity = getattr(self.config, "wandb_entity", None)
        wandb_project = getattr(self.config, "wandb_project", None)
        entity_placeholders = {
            "",
            "none",
            "null",
            "your_wandb_entity",
            "your-wandb-entity",
            "your_name",
        }
        project_placeholders = {
            "",
            "none",
            "null",
            "your_wandb_project",
            "your-wandb-project",
            "your_project",
        }
        normalized_entity = "" if wandb_entity is None else str(wandb_entity).strip()
        normalized_project = "" if wandb_project is None else str(wandb_project).strip()
        if normalized_project.lower() in project_placeholders:
            logger.warning("W&B disabled because `wandb_project` is not configured with a real value.")
            return

        init_kwargs = {
            "name": self.config.run_id,
            "dir": os.path.join(self.config.output_dir, "wandb"),
            "project": normalized_project,
            "group": "vla-train",
        }

        if normalized_entity.lower() not in entity_placeholders:
            init_kwargs["entity"] = normalized_entity
        wandb_mode = getattr(self.config, "wandb_mode", None)
        if wandb_mode:
            init_kwargs["mode"] = wandb_mode

        try:
            wandb.init(**init_kwargs)
            self.wandb_enabled = True
        except CommError as exc:
            logger.warning(
                "W&B init failed with a communication/permission error: %s. "
                "Continuing with local logging only. "
                "Check `wandb_entity`/`wandb_project`, or set `WANDB_MODE=disabled`.",
                exc,
            )
        except Exception as exc:
            logger.warning("W&B init failed unexpectedly: %s. Continuing with local logging only.", exc)

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            save_accessed_config_for_eval(self.config, output_dir / "config.yaml")
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")


    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(
                self.model,
                pretrained_checkpoint,
                reload_modules=reload_modules,
                interpolate_action_position_embedding=getattr(
                    self.config.trainer,
                    "interpolate_action_position_embedding",
                    None,
                ),
                pretrained_action_horizon=getattr(self.config.trainer, "pretrained_action_horizon", None),
                target_action_horizon=getattr(self.config.framework.action_model, "action_horizon", None),
            )
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _is_deepspeed_zero3(self) -> bool:
        ds_config = getattr(self.accelerator, "deepspeed_config", None) or {}
        zero_config = ds_config.get("zero_optimization", {}) if isinstance(ds_config, dict) else {}
        try:
            return int(zero_config.get("stage", 0)) == 3
        except (TypeError, ValueError):
            return False

    def _get_model_state_dict_for_save(self):
        # ZeRO-3 consolidation must be entered by every rank; it returns a state dict only on rank 0.
        if self._is_deepspeed_zero3():
            return self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            return self.accelerator.get_state_dict(self.model)
        return None

    def _save_state_dict_file(self, state_dict, *, pt_path: str, safetensors_path: str) -> None:
        save_format = getattr(self.config.trainer, "save_format", "pt")
        if state_dict is None:
            raise RuntimeError("Unable to save model: gathered state_dict is empty on the main process.")
        if save_format == "safetensors":
            from safetensors.torch import save_file

            save_file(state_dict, safetensors_path)
        elif save_format == "pt":
            torch.save(state_dict, pt_path)
        else:
            raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

    def _save_checkpoint(self):
        """Save current training state."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
        state_dict = self._get_model_state_dict_for_save()
        if self.accelerator.is_main_process:
            self._save_state_dict_file(
                state_dict,
                pt_path=checkpoint_path + "_pytorch_model.pt",
                safetensors_path=checkpoint_path + "_model.safetensors",
            )

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                save_accessed_config_for_eval(self.config, output_dir / "config.yaml")
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and (not dist.is_initialized() or dist.get_rank() == 0):
            current_lrs = self.lr_scheduler.get_last_lr()
            metrics["learning_rate"] = current_lrs[0]
            for group, lr in zip(self.optimizer.param_groups, current_lrs):
                group_name = group.get("name", "group").replace(".", "/")
                metrics[f"lr/{group_name}"] = lr
            metrics["epoch"] = self._calculate_epoch_progress()
            metrics["micro_steps_seen"] = (
                self.completed_steps * self.accelerator.gradient_accumulation_steps
            )
            metrics["samples_seen"] = self.completed_steps * self.total_batch_size
            if self.wandb_enabled:
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self.wandb_enabled = False
                    logger.warning("W&B logging failed at step %s: %s. Disabling W&B for the rest of the run.", self.completed_steps, exc)
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""

        self.vla_iter = iter(self.vla_train_dataloader)

    def _average_accumulated_action_loss(self, action_loss: float, optimizer_stepped: bool) -> float:
        """Average local microbatch losses within one optimizer step."""
        self._action_loss_sum += float(action_loss)
        self._action_loss_count += 1
        if not optimizer_stepped:
            return float(action_loss)

        averaged_loss = self._action_loss_sum / self._action_loss_count
        self._action_loss_sum = 0.0
        self._action_loss_count = 0
        return averaged_loss

    def _log_rank_timing_summary(self, data_time: float, model_time: float, step_time: float):
        if self.rank_timing_log_interval <= 0:
            return
        if self.completed_steps == 0 or self.completed_steps % self.rank_timing_log_interval != 0:
            return

        local_metrics = torch.tensor(
            [data_time, model_time, step_time],
            device=self.accelerator.device,
            dtype=torch.float64,
        )
        if not dist.is_initialized():
            logger.info(
                "Rank timing summary: step=%s data=%.3fs model=%.3fs step=%.3fs",
                self.completed_steps,
                data_time,
                model_time,
                step_time,
            )
            return

        gathered_metrics = [torch.zeros_like(local_metrics) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_metrics, local_metrics)

        if dist.get_rank() != 0:
            return

        stacked = torch.stack([tensor.detach().cpu() for tensor in gathered_metrics], dim=0).numpy()
        rank_step_times = [round(float(value), 3) for value in stacked[:, 2]]
        slowest_rank = int(np.argmax(stacked[:, 2]))
        logger.info(
            "Rank timing summary: step=%s data[min/mean/max]=%.3f/%.3f/%.3f "
            "model[min/mean/max]=%.3f/%.3f/%.3f step[min/mean/max]=%.3f/%.3f/%.3f slowest_rank=%s",
            self.completed_steps,
            float(stacked[:, 0].min()),
            float(stacked[:, 0].mean()),
            float(stacked[:, 0].max()),
            float(stacked[:, 1].min()),
            float(stacked[:, 1].mean()),
            float(stacked[:, 1].max()),
            float(stacked[:, 2].min()),
            float(stacked[:, 2].mean()),
            float(stacked[:, 2].max()),
            slowest_rank,
        )
        if self.log_rank_timing_details:
            logger.info("Rank timing detail: step=%s rank_step_times=%s", self.completed_steps, rank_step_times)

    def _maybe_log_slow_step_summary(self, data_time: float, model_time: float, step_time: float):
        if self.slow_batch_threshold_s <= 0:
            return

        local_is_slow = step_time >= self.slow_batch_threshold_s
        if not dist.is_initialized():
            if local_is_slow:
                logger.warning(
                    "Slow step detected: step=%s data_time=%.3fs model_time=%.3fs step_time=%.3fs threshold=%.3fs",
                    self.completed_steps,
                    data_time,
                    model_time,
                    step_time,
                    self.slow_batch_threshold_s,
                )
            return

        slow_flag = torch.tensor([1 if local_is_slow else 0], device=self.accelerator.device, dtype=torch.int32)
        dist.all_reduce(slow_flag, op=dist.ReduceOp.MAX)
        if slow_flag.item() == 0:
            return

        local_metrics = torch.tensor(
            [data_time, model_time, step_time, 1.0 if local_is_slow else 0.0],
            device=self.accelerator.device,
            dtype=torch.float64,
        )
        gathered_metrics = [torch.zeros_like(local_metrics) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_metrics, local_metrics)

        if dist.get_rank() != 0:
            return

        stacked = torch.stack([tensor.detach().cpu() for tensor in gathered_metrics], dim=0).numpy()
        rank_step_times = [round(float(value), 3) for value in stacked[:, 2]]
        slow_ranks = [int(idx) for idx, value in enumerate(stacked[:, 3]) if value > 0.5]
        slowest_rank = int(np.argmax(stacked[:, 2]))
        logger.warning(
            "Slow step detected: step=%s threshold=%.3fs slowest_rank=%s slow_ranks=%s "
            "data[min/mean/max]=%.3f/%.3f/%.3f model[min/mean/max]=%.3f/%.3f/%.3f "
            "step[min/mean/max]=%.3f/%.3f/%.3f",
            self.completed_steps,
            self.slow_batch_threshold_s,
            slowest_rank,
            slow_ranks,
            float(stacked[:, 0].min()),
            float(stacked[:, 0].mean()),
            float(stacked[:, 0].max()),
            float(stacked[:, 1].min()),
            float(stacked[:, 1].mean()),
            float(stacked[:, 1].max()),
            float(stacked[:, 2].min()),
            float(stacked[:, 2].mean()),
            float(stacked[:, 2].max()),
        )
        if self.log_rank_timing_details:
            logger.warning("Slow step detail: step=%s rank_step_times=%s", self.completed_steps, rank_step_times)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if not hasattr(self, "vla_epoch_count"):
                self.vla_epoch_count = 0
            self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                self.vla_train_dataloader, self.vla_epoch_count
            )

            batch_vla = next(self.vla_iter)



        if not getattr(self, "_sample_fingerprint_recorded", False):
            rank = dist.get_rank() if dist.is_initialized() else 0
            fingerprint = [
                example.get("_sample_id")
                for example in batch_vla
                if example.get("_sample_id") is not None
            ]
            fingerprint_path = Path(self.config.output_dir) / f"sample_fingerprint_rank{rank}.json"
            with open(fingerprint_path, "w", encoding="utf-8") as file:
                json.dump(fingerprint, file, indent=2, sort_keys=True)
            self._sample_fingerprint_recorded = True

        return batch_vla

    def train(self):
        """Execute training loop."""
        self._log_training_config()
        self._create_data_iterators()
        self.optimizer.zero_grad()
        progress_bar = tqdm(
            range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process,
            initial=0,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            optimizer_stepped = step_metrics.pop("_optimizer_step", self.accelerator.sync_gradients)
            step_metrics["action_dit_loss"] = self._average_accumulated_action_loss(
                step_metrics["action_dit_loss"],
                optimizer_stepped,
            )
            if optimizer_stepped:
                progress_bar.update(1)
                self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if optimizer_stepped and self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            step_metrics["data_time"] = t_end_data - t_start_data
            step_metrics["model_time"] = t_end_model - t_start_model
            step_metrics["step_time"] = t_end_model - t_start_data
            if optimizer_stepped:
                self._maybe_log_slow_step_summary(
                    data_time=step_metrics["data_time"],
                    model_time=step_metrics["model_time"],
                    step_time=step_metrics["step_time"],
                )
                self._log_rank_timing_summary(
                    data_time=step_metrics["data_time"],
                    model_time=step_metrics["model_time"],
                    step_time=step_metrics["step_time"],
                )
                self._log_metrics(step_metrics)


            if optimizer_stepped and self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

            if self.completed_steps >= self.config.trainer.max_train_steps:
                break

        self._finalize_training()

    def eval_action_model(self, step_metrics: dict = None) -> float:
        """Run deterministic action-eval on a fixed batch and attach score to metrics."""
        if self._action_eval_examples is None:
            self._action_eval_examples = copy.deepcopy(self._get_next_batch())
        examples = copy.deepcopy(self._action_eval_examples)
        actions = [example["action"] for example in examples]
        action_masks = [
            example.get("action_mask", np.ones_like(example["action"], dtype=bool))
            for example in examples
        ]
        # Match the rollout configuration used by Robotwin evaluation.  The
        # framework default is cfg_scale=5, which can greatly amplify early
        # diffusion samples and makes this diagnostic incomparable with the
        # actual cfg_scale=1 rollout.
        eval_seed = int(getattr(self.config, "seed", 0)) + self.accelerator.process_index
        if self.accelerator.device.type == "cuda":
            cuda_idx = self.accelerator.device.index if self.accelerator.device.index is not None else torch.cuda.current_device()
            cuda_devices = [cuda_idx]
        else:
            cuda_devices = []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(eval_seed)
            output_dict = self.accelerator.unwrap_model(self.model).predict_action(
                examples=examples,
                use_ddim=True,
                num_ddim_steps=20,
                cfg_scale=1.0,
            )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            action_masks = np.asarray(action_masks, dtype=bool)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            mse_score = score / num_pots
            step_metrics["mse_score"] = mse_score
            sq_error = (normalized_actions - actions) ** 2
            if action_masks.any():
                step_metrics["mse_score_active"] = float(sq_error[action_masks].mean())
                step_metrics["rmse_score_active"] = float(np.sqrt(step_metrics["mse_score_active"]))
            if True:
                joint_mask = action_masks.copy()
                gripper_mask = np.zeros_like(action_masks, dtype=bool)
                if actions.shape[-1] == 14 and self.config.datasets.vla_data.get("action_type") in {
                    "abs_qpos", "delta_qpos", "rel_qpos"
                }:
                    # Raw bimanual qpos: [left joints (6), gripper, right joints (6), gripper].
                    gripper_mask[..., [6, 13]] = action_masks[..., [6, 13]]
                    joint_mask[..., [6, 13]] = False
                elif actions.shape[-1] == 16:
                    gripper_mask[..., [7, 15]] = action_masks[..., [7, 15]]
                    joint_mask[..., [7, 15]] = False
                elif actions.shape[-1] >= 116:
                    heterogeneous_action_slots = _as_bool(
                        self.config.datasets.vla_data.get("heterogeneous_action_slots", False)
                    )
                    gripper_indices = [128, 129] if heterogeneous_action_slots else [114, 115]
                    gripper_mask[..., gripper_indices] = action_masks[..., gripper_indices]
                    joint_mask[..., gripper_indices] = False
                if joint_mask.any():
                    step_metrics["mse_score_joints"] = float(sq_error[joint_mask].mean())
                if gripper_mask.any():
                    gripper_targets = actions[gripper_mask]
                    gripper_predictions = normalized_actions[gripper_mask]
                    step_metrics["mse_score_gripper"] = float(sq_error[gripper_mask].mean())
                    step_metrics["gripper_accuracy"] = float(
                        ((gripper_predictions > 0.49) == (gripper_targets > 0.49)).mean()
                    )
                self.accelerator.print(
                    f"Action eval step={self.completed_steps} (DDIM20, CFG=1): "
                    f"legacy_l2_per_element={mse_score:.8f}, "
                    f"mse_score_active={step_metrics.get('mse_score_active', float('nan')):.8f}, "
                    f"mse_score_joints={step_metrics.get('mse_score_joints', float('nan')):.8f}, "
                    f"mse_score_gripper={step_metrics.get('mse_score_gripper', float('nan')):.8f}, "
                    f"gripper_accuracy={step_metrics.get('gripper_accuracy', float('nan')):.4f}"
                )

        del examples
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")
            logger.info(f"  Rank timing log interval = {self.rank_timing_log_interval}")
            logger.info(f"  Slow batch threshold (s) = {self.slow_batch_threshold_s}")

    def _train_step(self, batch_vla, batch_vlm=None):
        """Execute single training step."""
        forward_kwargs = {}
        state_dropout = self.config.framework.get("web_vla", {}).get("state_dropout", {})
        if state_dropout.get("enabled", False):
            if self.config.framework.name != "WebVLAPaliGemma":
                raise ValueError("Scheduled state dropout is supported by WebVLAPaliGemma only")
            # Stable across accumulation microbatches and restored from the
            # checkpoint step on resume; never inferred from forward-call count.
            forward_kwargs["optimizer_step"] = self.completed_steps
        if hasattr(self.model, "is_gradient_accumulation_boundary") and hasattr(self.model, "backward"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla, **forward_kwargs)
                action_loss = output_dict["action_loss"]

            self.model.backward(action_loss)
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            post_backward_metrics = (
                unwrapped_model.pop_post_backward_metrics()
                if hasattr(unwrapped_model, "pop_post_backward_metrics")
                else {}
            )
            optimizer_stepped = bool(self.model.is_gradient_accumulation_boundary())
            self.model.step()
            if optimizer_stepped:
                self.lr_scheduler.step()

            metrics = {
                "action_dit_loss": action_loss.item(),
                "_optimizer_step": optimizer_stepped,
            }
            for key, value in output_dict.items():
                if key == "action_loss" or not isinstance(value, torch.Tensor):
                    continue
                if value.numel() == 1:
                    metrics[key] = value.detach().float().item()
            for key, value in post_backward_metrics.items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    metrics[key] = value.detach().float().item()
            return metrics

        with self.accelerator.accumulate(self.model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output_dict = self.model.forward(batch_vla, **forward_kwargs)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss

            self.accelerator.backward(total_loss)
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            post_backward_metrics = (
                unwrapped_model.pop_post_backward_metrics()
                if hasattr(unwrapped_model, "pop_post_backward_metrics")
                else {}
            )

            if self.accelerator.sync_gradients and self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

            if self.accelerator.sync_gradients:
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

        metrics = {
            "action_dit_loss": action_loss.item(),
            "_optimizer_step": self.accelerator.sync_gradients,
        }
        for key, value in output_dict.items():
            if key == "action_loss" or not isinstance(value, torch.Tensor):
                continue
            if value.numel() == 1:
                metrics[key] = value.detach().float().item()
        for key, value in post_backward_metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                metrics[key] = value.detach().float().item()
        return metrics

    def _finalize_training(self):
        """Training end processing."""
        save_final_model = _as_bool(
            getattr(self.config.trainer, "save_final_model", True),
            default=True,
        )
        self.accelerator.wait_for_everyone()
        if save_final_model:
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            if self.accelerator.is_main_process:
                os.makedirs(final_checkpoint, exist_ok=True)
            state_dict = self._get_model_state_dict_for_save()
            if self.accelerator.is_main_process:
                save_format = getattr(self.config.trainer, "save_format", "pt")
                model_filename = "model.safetensors" if save_format == "safetensors" else "pytorch_model.pt"
                self._save_state_dict_file(
                    state_dict,
                    pt_path=os.path.join(final_checkpoint, "pytorch_model.pt"),
                    safetensors_path=os.path.join(final_checkpoint, "model.safetensors"),
                )
                vla_data_config = self.config.datasets.vla_data
                training_seed = getattr(self.config, "seed", 3047)
                training_seed = 3047 if training_seed is None else int(training_seed)
                data_seed = getattr(vla_data_config, "data_seed", training_seed)
                data_seed = training_seed if data_seed is None else int(data_seed)
                init_seed = getattr(self.config, "init_seed", training_seed)
                init_seed = training_seed if init_seed is None else int(init_seed)
                completion_data = {
                    "status": "complete",
                    "run_id": str(self.config.run_id),
                    "completed_steps": int(self.completed_steps),
                    "max_train_steps": int(self.config.trainer.max_train_steps),
                    "action_mode": str(getattr(vla_data_config, "action_mode", "abs")),
                    "training_seed": training_seed,
                    "data_seed": data_seed,
                    "init_seed": init_seed,
                    "world_size": int(self.accelerator.num_processes),
                    "per_device_batch_size": int(vla_data_config.per_device_batch_size),
                    "gradient_accumulation_steps": int(self.accelerator.gradient_accumulation_steps),
                    "global_batch_size": int(self.total_batch_size),
                    "model_file": model_filename,
                }
                completion_path = os.path.join(final_checkpoint, "training_complete.json")
                temporary_completion_path = f"{completion_path}.tmp.{os.getpid()}"
                with open(temporary_completion_path, "w", encoding="utf-8") as file:
                    json.dump(completion_data, file, indent=2, sort_keys=True)
                    file.write("\n")
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(temporary_completion_path, completion_path)
                logger.info(f"Training complete. Final model saved at {final_checkpoint}")
                logger.info(f"Training completion marker saved at {completion_path}")
        elif self.accelerator.is_main_process:
            logger.info("Training complete. Final model save disabled by trainer.save_final_model=false.")

        if self.accelerator.is_main_process and self.wandb_enabled:
            try:
                wandb.finish()
            except Exception as exc:
                logger.warning("W&B finalize failed: %s", exc)

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    gradient_accumulation_steps = int(
        OmegaConf.select(cfg, "trainer.gradient_accumulation_steps", default=1) or 1
    )
    use_ds = os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() == "true"
    deepspeed_plugin = DeepSpeedPlugin(gradient_accumulation_steps=gradient_accumulation_steps) if use_ds else None
    accelerator = Accelerator(
        deepspeed_plugin=deepspeed_plugin,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    logger.info("VLA Training :: Warming Up")
    accelerator.print(accelerator.state)

    training_seed = OmegaConf.select(cfg, "seed", default=3047)
    training_seed = 3047 if training_seed is None else int(training_seed)
    initialization_seed_override = OmegaConf.select(cfg, "init_seed", default=None)
    initialization_seed = (
        training_seed if initialization_seed_override is None else int(initialization_seed_override)
    )
    set_seed(initialization_seed)
    accelerator.print(f"Initialization seed = {initialization_seed}")

    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    vla = build_framework(cfg)
    if initialization_seed_override is not None:
        set_seed(training_seed)
        accelerator.print(f"Training seed restored after model build = {training_seed}")
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)
    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )
    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception as exc:
            # The final checkpoint is already saved and trainer.train() has
            # completed its cross-rank synchronization. NCCL may still fail
            # while tearing down a memory-saturated process; cleanup must not
            # turn a completed training run into an scheduled retry.
            logger.warning("Ignoring distributed teardown failure after successful training: %s", exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="starVLA/config/training/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        print("🔍 Rank 0 waiting for debugger attach on port 10092...")
        debugpy.wait_for_client()

    main(cfg)
