"""
metrics.py

Utility classes defining a Metrics container and multiple Trackers to enable model/stage-specific logging to various
endpoints (e.g., JSONL local logs, Weights & Biases).
"""

from typing import Tuple
import os
import re
import json
import numpy as np
import torch
import torch.nn.functional as F

from accelerate.logging import get_logger

logger = get_logger(__name__)


# === Define Tracker Interface ===
#

# utils/cli_parser.py


def normalize_dotlist_args(args):
    """
    Convert ['--x.y', 'val'] and ['--flag'] → ['x.y=val', 'flag=true']
    """
    normalized = []
    skip = False
    for i in range(len(args)):
        if skip:
            skip = False
            continue

        arg = args[i]
        if arg.startswith("--"):
            key = arg.lstrip("-")
            if "=" in key:
                normalized.append(key)
            elif i + 1 < len(args) and not args[i + 1].startswith("--"):
                normalized.append(f"{key}={args[i + 1]}")
                skip = True
            else:
                normalized.append(f"{key}=true")
        else:
            pass  # skip orphaned values
    return normalized


def build_param_lr_groups(model, cfg):
    """
    build multiple param groups based on cfg.trainer.learning_rate.
    support specifying different learning rates for different modules, the rest use base.

    Args:
        vla: nn.Module model object
        cfg: config object, requires cfg.trainer.learning_rate dictionary

    Returns:
        List[Dict]: param_groups that can be used to build optimizer with torch.optim
    """

    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-4)  # default base learning rate


    freeze_modules = cfg.trainer.get("freeze_modules", "")
    if not isinstance(freeze_modules, str):
        freeze_modules = ""
    freeze_patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()]

    used_params = set()
    frozen_params = set()
    param_groups = []

    for freeze_path in freeze_patterns:
        module = model
        try:
            for attr in freeze_path.split("."):
                module = getattr(module, attr)
            frozen_params.update(id(p) for p in module.parameters())
        except AttributeError:
            print(f"⚠️ freeze module path does not exist: {freeze_path}")
            continue

    for module_name, lr in lr_cfg.items():
        if module_name == "base":
            continue
        # try to find the module under vla by module_name (support nested paths)
        module = model
        try:
            for attr in module_name.split("."):
                module = getattr(module, attr)
            # Keep optimizer groups consistent with module-level freeze options.
            params = [p for p in module.parameters() if p.requires_grad and id(p) not in frozen_params]
            if params:  # only add param group if there are trainable parameters
                param_groups.append({"params": params, "lr": lr, "name": module_name})
                used_params.update(id(p) for p in params)
        except AttributeError:
            ReferenceError(f"⚠️ module path `{module_name}` not found in vla")

    # assign base learning rate to the remaining unused parameters (exclude frozen ones)
    other_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in used_params and id(p) not in frozen_params
    ]
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})

    if not param_groups:
        raise ValueError("No trainable parameters found after applying freeze options and optimizer grouping.")

    return param_groups


def _is_rank0() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def only_main_process(func):
    """
    decorator: only run in main process (rank=0)
    """

    def wrapper(*args, **kwargs):
        if dist.is_initialized() and dist.get_rank() != 0:
            return None  # non-main process does not execute
        return func(*args, **kwargs)

    return wrapper


from torchvision.ops import box_iou
from PIL import Image


def resize_images(images, target_size=(224, 224)):
    """
    recursively resize all images in the nested list.

    :param images: nested list of images or single image.
    :param target_size: target size (width, height) after resizing.
    :return: resized images list, keeping the original nested structure.
    """
    if isinstance(images, Image.Image):  # if it is a single PIL image
        return images.resize(target_size)
    elif isinstance(images, list):  # if it is a list, recursively process each element
        return [resize_images(img, target_size) for img in images]
    else:
        raise ValueError("Unsupported image type or structure.")


import torch.distributed as dist


class TrainerUtils:
    @staticmethod
    def freeze_backbones(model, freeze_modules=""):
        """
        directly freeze the specified submodules based on the relative module path list (patterns), no longer recursively find all submodule names:
          - patterns: read from config.trainer.freeze_modules, separated by commas to get the "relative path" list
            for example "web_vla.backbone, action_model.net",
            it means to freeze model.web_vla.backbone and model.action_model.net.

        Args:
            model: nn.Module model object
            freeze_modules: relative module path list (patterns)

        Returns:
            model: nn.Module model object
        return:
          - model:
        """
        frozen = []
        print("#"*30)
        print(freeze_modules)
        if freeze_modules and type(freeze_modules) == str:
            # split and remove whitespace
            patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()] if freeze_modules else []

            for path in patterns:
                # split the "relative path" by dots, for example "action_model.net" → ["action_model", "net"]
                attrs = path.split(".")
                module = model
                try:
                    for attr in attrs:
                        module = getattr(module, attr)
                    # if the module is successfully get, freeze it and its all submodule parameters
                    for param in module.parameters():
                        param.requires_grad = False
                    frozen.append(path)
                except AttributeError:
                    # if the attribute does not exist, skip and print warning
                    print(f"⚠️ module path does not exist, cannot freeze: {path}")
                    continue

        # accelerator.wait_for_everyone()  # synchronize when distributed training
        if dist.get_rank == 0:
            print(f"🔒 Frozen modules with re pattern: {frozen}")
        return model

    @staticmethod
    def print_trainable_parameters(model):
        """
        print the total number of parameters and trainable parameters of the model
        :param model: PyTorch model instance
        """
        if not _is_rank0():
            return
        print("📊 model parameter statistics:")
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"# Parameters (in millions): {num_params / 10**6:.3f} Total, {num_trainable_params / 10**6:.3f} Trainable"
        )
        return num_params, num_trainable_params

    @staticmethod
    @staticmethod
    def _as_bool(value, default=False):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    @staticmethod
    def _interpolate_action_position_embedding(
        model,
        checkpoint: dict,
        pretrained_action_horizon=None,
        target_action_horizon=None,
        key: str = "action_model.position_embedding.weight",
    ) -> dict:
        if key not in checkpoint:
            raise KeyError(f"Cannot interpolate action position embedding because `{key}` is missing in checkpoint.")

        if pretrained_action_horizon is None:
            pretrained_action_horizon = 16
        source_horizon = int(pretrained_action_horizon)

        if target_action_horizon is None:
            if not hasattr(model, "action_model") or not hasattr(model.action_model, "action_horizon"):
                raise AttributeError("Cannot infer target action horizon from model.action_model.action_horizon.")
            target_action_horizon = model.action_model.action_horizon
        target_horizon = int(target_action_horizon)

        if source_horizon <= 0 or target_horizon <= 0:
            raise ValueError(
                f"Action horizon values must be positive, got source={source_horizon}, target={target_horizon}."
            )
        if source_horizon == target_horizon:
            if _is_rank0():
                print(
                    f"ℹ️ skip action position interpolation: source and target horizons are both {source_horizon}"
                )
            return checkpoint

        source = checkpoint[key]
        target = model.state_dict().get(key)
        if target is None:
            raise KeyError(f"Cannot interpolate action position embedding because current model has no `{key}`.")
        if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
            raise ValueError(
                f"Cannot interpolate `{key}` from {tuple(source.shape)} to {tuple(target.shape)}."
            )
        if source_horizon > source.shape[0]:
            raise ValueError(
                f"pretrained_action_horizon={source_horizon} exceeds checkpoint `{key}` length {source.shape[0]}."
            )
        if target_horizon > source.shape[0]:
            raise ValueError(
                f"target_action_horizon={target_horizon} exceeds checkpoint `{key}` length {source.shape[0]}."
            )
        if target_horizon > target.shape[0]:
            raise ValueError(
                f"target_action_horizon={target_horizon} exceeds model `{key}` length {target.shape[0]}."
            )

        source_steps = source[:source_horizon].float().transpose(0, 1).unsqueeze(0)
        resized_steps = F.interpolate(
            source_steps,
            size=target_horizon,
            mode="linear",
            align_corners=True,
        ).squeeze(0).transpose(0, 1).to(dtype=source.dtype)

        resized = source.clone()
        resized[:target_horizon] = resized_steps
        checkpoint = dict(checkpoint)
        checkpoint[key] = resized

        if _is_rank0():
            print(
                f"✅ interpolated {key}[0:{source_horizon}] -> [0:{target_horizon}] "
                f"for standard GR00T action position embedding"
            )
        return checkpoint

    @staticmethod
    def load_pretrained_backbones(
        model,
        checkpoint_path=None,
        reload_modules=None,
        interpolate_action_position_embedding=None,
        pretrained_action_horizon=None,
        target_action_horizon=None,
    ):
        """
        load checkpoint:
        - if reload_modules is set, load by path part
        - otherwise → load the entire model parameters (overwrite model)

        return:
            replace, loaded_modules: list of module paths that successfully loaded parameters; if global load, then ["<full_model>"]
        """
        if not checkpoint_path:
            return []
        if _is_rank0():
            print(f"📦 loading checkpoint: {checkpoint_path}")
        try:
            if _is_safetensors_path(checkpoint_path):
                from safetensors.torch import load_file

                checkpoint = load_file(checkpoint_path)
            else:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
        except Exception as e:
            raise RuntimeError(f"❌ loading checkpoint failed: {e}")

        interpolate_action_position_embedding = TrainerUtils._as_bool(
            interpolate_action_position_embedding,
            default=TrainerUtils._as_bool(
                os.environ.get("INTERPOLATE_ACTION_POSITION_EMBEDDING"),
                default=False,
            ),
        )
        if pretrained_action_horizon is None:
            pretrained_action_horizon = os.environ.get("PRETRAINED_ACTION_HORIZON")
        if target_action_horizon is None:
            target_action_horizon = os.environ.get("TARGET_ACTION_HORIZON")

        if interpolate_action_position_embedding:
            checkpoint = TrainerUtils._interpolate_action_position_embedding(
                model,
                checkpoint,
                pretrained_action_horizon=pretrained_action_horizon,
                target_action_horizon=target_action_horizon,
            )

        loaded_modules = []

        if reload_modules:  # partial load
            module_paths = [p.strip() for p in reload_modules.split(",") if p.strip()]
            for path in module_paths:
                reload_modules = path.split(".")
                module = model
                try:
                    for module_name in reload_modules:  # find the module to modify level by level
                        module = getattr(module, module_name)
                    prefix = path + "."
                    sub_state_dict = {k[len(prefix) :]: v for k, v in checkpoint.items() if k.startswith(prefix)}
                    if sub_state_dict:
                        module.load_state_dict(sub_state_dict, strict=True)
                        if _is_rank0():
                            print(f"✅ parameters loaded to module '{path}'")
                        loaded_modules.append(path)
                    else:
                        print(f"⚠️ parameters not found in checkpoint '{path}'")
                except AttributeError:
                    print(f"❌ cannot find module path: {path}")
        else:  # full load
            try:
                model.load_state_dict(checkpoint, strict=False)
                if _is_rank0():
                    print("✅ loaded <full_model> model parameters")
                loaded_modules = ["<full_model>"]
            except Exception as e:
                raise RuntimeError(f"❌ loading full model failed: {e}")
        return model

    @staticmethod
    def print_freeze_status(model):
        """
        print the freezing status of each parameter in the model
        :param model: PyTorch model instance
        """
        for name, param in model.named_parameters():
            status = "Frozen" if not param.requires_grad else "Trainable"
            print(f"{name:60s}  |  {status}")

    @staticmethod
    def setup_distributed_training(accelerator, *components):
        """
        use Accelerator to prepare distributed training components
        :param accelerator: Accelerate instance
        :param components: any number of components (such as model, optimizer, dataloader, etc.)
        :return: prepared distributed components (in the same order as input)
        """

        # use accelerator.prepare method to wrap components
        prepared_components = accelerator.prepare(*components)
        return prepared_components

    @staticmethod
    def euclidean_distance(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        return np.linalg.norm(predicted - ground_truth)

    @staticmethod
    def _reset_dataloader(dataloader, epoch_counter):
        """Advance the loader, sampler and dataset before workers prefetch."""
        epoch_counter += 1

        # Accelerate owns an iteration counter as well as the wrapped sampler.
        set_loader_epoch = getattr(dataloader, "set_epoch", None)
        if callable(set_loader_epoch):
            set_loader_epoch(epoch_counter)
        else:
            set_sampler_epoch = getattr(getattr(dataloader, "sampler", None), "set_epoch", None)
            if callable(set_sampler_epoch):
                set_sampler_epoch(epoch_counter)

        # Some wrappers update only the sampler. Notify the dataset explicitly
        # so its persistent workers see the epoch before the next iterator.
        set_dataset_epoch = getattr(getattr(dataloader, "dataset", None), "set_epoch", None)
        if callable(set_dataset_epoch):
            set_dataset_epoch(epoch_counter)

        return iter(dataloader), epoch_counter

    @staticmethod
    def extract_json_from_string(input_string):
        """
        extract valid JSON part from string and convert to dictionary.

        Args:
            input_string (str): string containing extra characters.

        Returns:
            dict: dictionary extracted and parsed.
        """
        json_match = re.search(r"{.*}", input_string, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                print(f"JSON decode failed: {e}")
                return None
        else:
            print("No valid JSON part found")
            return None

    def _get_latest_checkpoint(self, checkpoint_dir):
        """Find the latest checkpoint in the directory based on step number."""
        if not os.path.exists(checkpoint_dir):
            self.accelerator.print(f"No checkpoint directory found at {checkpoint_dir}")
            return None, 0

        # Find all checkpoints matching the naming convention, supports .pt and .safetensors
        checkpoints = [
            f for f in os.listdir(checkpoint_dir) 
            if re.match(r"steps_(\d+)_(?:pytorch_model\.pt|model\.safetensors)$", f)
            and os.path.isfile(os.path.join(checkpoint_dir, f))  # ensure it is a file
        ]

        if not checkpoints:
            self.accelerator.print(f"No checkpoints found in {checkpoint_dir}")
            return None, 0

        # Extract step numbers and sort
        try:
            checkpoints_with_steps = [
                (ckpt, int(re.search(r"steps_(\d+)_(?:pytorch_model\.pt|model\.safetensors)$", ckpt).group(1)))
                for ckpt in checkpoints
            ]
        except AttributeError as e:
            self.accelerator.print(f"Error parsing checkpoint filenames: {e}")
            return None, 0

        # Sort by step number and get the latest checkpoint
        checkpoints_with_steps.sort(key=lambda x: x[1])
        latest_checkpoint, completed_steps = checkpoints_with_steps[-1]

        latest_checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
        self.accelerator.print(f"Latest checkpoint found: {latest_checkpoint_path}")
        return latest_checkpoint_path, completed_steps

import os


def is_main_process():
    rank = int(os.environ.get("RANK", 0))  # if RANK is not set, default to 0
    return rank == 0


def _is_safetensors_path(path):
    """Check if a path refers to a safetensors file."""
    return str(path).endswith(".safetensors")
