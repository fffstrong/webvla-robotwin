"""
Base framework abstraction providing:
- Pretrained loading (config + normalization stats + weights)
- Action space utilities (dimension, stats, (un)normalization)
- Trainable module discovery helper
Note: No device placement or optimizer concerns handled here (delegated to trainer).
"""

import importlib
import os
import pkgutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from transformers import PretrainedConfig, PreTrainedModel

from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config
from starVLA.model.tools import FRAMEWORK_REGISTRY, FrameworkTools, auto_get_trainable_modules
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)
_FRAMEWORKS_IMPORTED = False
_FRAMEWORK_MODULE_BY_NAME = {
    "WebVLAPaliGemma": "starVLA.model.framework.VLM4A.WebVLAPaliGemma",
}
_PALIGEMMA_MODEL_ID = "google/paligemma2-3b-mix-224"
_PALIGEMMA_DEFAULT_CACHE = Path(
    "weights/paligemma2-3b-mix-224"
)
_PALIGEMMA_REQUIRED_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
)
_PALIGEMMA_WEIGHT_MARKERS = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
)


def _paligemma_snapshot_is_complete(snapshot_dir: Optional[Path]) -> bool:
    if snapshot_dir is None or not snapshot_dir.is_dir():
        return False
    if any(not (snapshot_dir / filename).is_file() for filename in _PALIGEMMA_REQUIRED_FILES):
        return False
    return any((snapshot_dir / filename).is_file() for filename in _PALIGEMMA_WEIGHT_MARKERS)


def _paligemma_snapshot_from_repo_cache(repo_cache: Path) -> Optional[Path]:
    repo_cache = repo_cache.expanduser()
    if _paligemma_snapshot_is_complete(repo_cache):
        return repo_cache

    refs_main = repo_cache / "refs" / "main"
    if refs_main.is_file():
        try:
            ref = refs_main.read_text().strip()
        except OSError:
            ref = ""
        if ref:
            snapshot_dir = repo_cache / "snapshots" / ref
            if _paligemma_snapshot_is_complete(snapshot_dir):
                return snapshot_dir

    snapshots_dir = repo_cache / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    for snapshot_dir in sorted(snapshots_dir.iterdir()):
        if _paligemma_snapshot_is_complete(snapshot_dir):
            return snapshot_dir
    return None


def _hf_repo_cache_candidates(model_id: str) -> List[Path]:
    repo_name = f"models--{model_id.replace('/', '--')}"
    candidates: List[Path] = []
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        env_value = os.environ.get(env_name)
        if env_value:
            candidates.append(Path(env_value).expanduser() / repo_name)

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "hub" / repo_name)
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub" / repo_name)
    return candidates


def _resolve_paligemma_base_vlm(base_vlm: Any) -> Any:
    if str(base_vlm) != _PALIGEMMA_MODEL_ID:
        return base_vlm

    candidates: List[Path] = []
    for env_name in ("PALIGEMMA_BASE_VLM", "PALIGEMMA_LOCAL_SNAPSHOT"):
        env_value = os.environ.get(env_name)
        if env_value:
            candidates.append(Path(env_value).expanduser())

    cache_override = os.environ.get("PALIGEMMA_HF_CACHE_DIR")
    if cache_override:
        candidates.append(Path(cache_override).expanduser())
    candidates.append(_PALIGEMMA_DEFAULT_CACHE)
    candidates.append(Path(__file__).resolve().parents[3] / 'weights/paligemma2-3b-mix-224')
    candidates.extend(_hf_repo_cache_candidates(_PALIGEMMA_MODEL_ID))

    seen = set()
    for candidate in candidates:
        resolved_key = str(candidate)
        if resolved_key in seen:
            continue
        seen.add(resolved_key)
        snapshot_dir = _paligemma_snapshot_from_repo_cache(candidate)
        if snapshot_dir is not None:
            return str(snapshot_dir)
    return base_vlm


def _auto_import_framework_modules() -> None:
    global _FRAMEWORKS_IMPORTED
    if _FRAMEWORKS_IMPORTED:
        return

    _SKIP = {"__init__", "base_framework", "share_tools"}
    framework_dir = Path(__file__).resolve().parent

    # Scan top-level modules (backwards compat)
    for _, module_name, is_pkg in pkgutil.iter_modules([str(framework_dir)]):
        if module_name in _SKIP:
            continue
        if is_pkg:
            # Scan sub-packages (VLM4A/, WM4A/, etc.)
            sub_dir = framework_dir / module_name
            for _, sub_name, _ in pkgutil.iter_modules([str(sub_dir)]):
                if sub_name.startswith("_"):
                    continue
                importlib.import_module(f"starVLA.model.framework.{module_name}.{sub_name}")
        else:
            importlib.import_module(f"starVLA.model.framework.{module_name}")

    _FRAMEWORKS_IMPORTED = True


def build_framework(cfg): # The single entry point for building different model frameworks
    """
    Build a framework model from config.
    Args:
        cfg: Config object containing `cfg.framework.name`.
    Returns:
        nn.Module: Instantiated framework model.
    """
    if not hasattr(cfg, "framework") or not hasattr(cfg.framework, "name"):
        raise ValueError("Missing `cfg.framework.name`. The framework API now only accepts `framework.name`.")

    framework_id = cfg.framework.name
    module_path = _FRAMEWORK_MODULE_BY_NAME.get(str(framework_id))
    if module_path and framework_id not in FRAMEWORK_REGISTRY._registry:
        importlib.import_module(module_path)
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        _auto_import_framework_modules()
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        available = sorted(FRAMEWORK_REGISTRY._registry.keys())
        raise NotImplementedError(
            f"Framework `{framework_id}` is not implemented. Available frameworks: {available}"
        )

    if str(framework_id) == 'WebVLAPaliGemma' and hasattr(cfg.framework, 'web_vla'):
        _bv = cfg.framework.web_vla.get('base_vlm') if isinstance(cfg.framework.web_vla, dict) or hasattr(cfg.framework.web_vla, 'get') else getattr(cfg.framework.web_vla, 'base_vlm', None)
        _rbv = _resolve_paligemma_base_vlm(_bv or _PALIGEMMA_MODEL_ID)
        if _rbv != _bv:
            if isinstance(cfg.framework.web_vla, dict):
                cfg.framework.web_vla['base_vlm'] = _rbv
            else:
                cfg.framework.web_vla.base_vlm = _rbv
    model_class = FRAMEWORK_REGISTRY[framework_id]
    return model_class(cfg)


# PreTrainedModel, AutoModel, PretrainedConfig,  are so good, find sometime to study them
# TODO @JinhuiYE find sometime to merge yaml config with transformer config


class baseframework(PreTrainedModel):
    """
    Lightweight base class for higher-level VLA model assemblies.
    Subclasses are expected to:
      - Accept a structured config
      - Register components in __init__
      - Use provided helpers for action normalization handling
    """

    def __init__(self, hf_config=PretrainedConfig()) -> None:
        """
        Initialize base nn.Module. Subclasses add components.
        """

        super().__init__(hf_config)

    # ------------------------------------------------------------------
    # Soft-constraint interface: subclasses should override these.
    # Default implementations raise NotImplementedError so that IDE
    # tooling (e.g. pylance, mypy) flags missing overrides, while
    # still allowing PreTrainedModel instantiation (no ABC).
    # ------------------------------------------------------------------

    def forward(self, examples: List[dict], **kwargs) -> dict:
        """Training forward pass.

        Args:
            examples: List[dict], each dict requires at least:
                - image: List[PIL.Image]
                - lang: str
                - action: np.ndarray shaped [T, action_dim]

        Returns:
            dict: Must contain ``"action_loss"`` (torch.Tensor scalar).
                  May contain extra keys for logging (e.g. ``"kl_loss"``).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(examples) -> dict with 'action_loss' key."
        )

    def predict_action(self, examples: List[dict], **kwargs) -> dict:
        """Inference: predict future actions from observations.

        Args:
            examples: Same schema as *forward* (minus ``action`` which is optional).
            **kwargs: Framework-specific inference options (e.g. ``use_ddim``).

        Returns:
            dict: Must contain ``"normalized_actions"`` (np.ndarray [B, T, action_dim]).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement predict_action(examples) -> dict with 'normalized_actions' key."
        )

    # ------------------------------------------------------------------
    # Unified loss interface for Trainer
    # ------------------------------------------------------------------

    def supports_training_tag(self, tag: str) -> bool:
        """Return whether this framework can consume batches for *tag*."""
        if tag == "vla":
            return type(self).forward is not baseframework.forward

        return False

    def compute_loss(self, tag: str, batch, loss_scale: dict = None) -> Dict[str, torch.Tensor] | None:
        """Unified forward entry-point: route to the right forward by *tag*.

        The trainer calls ``model.compute_loss(tag, batch)`` for every
        ``(tag, batch)`` pair produced by :class:`DataLoaderManager`.
        The model internally dispatches:

        - ``"vla"`` → ``self.forward(batch)``
        - ``"vlm"`` → ``self.forward_vlm(batch)``

        Subclasses can override this to add more tags (e.g. ``"world"``).

        Args:
            tag: dataset type tag (``"vla"``, ``"vlm"``, …)
            batch: the batch produced by the corresponding DataLoader.
            loss_scale: ``{"vla": 1.0, "vlm": 0.1}`` per-tag loss multiplier.
                        Defaults to 1.0 for unspecified tags.

        Returns:
            dict[str, Tensor] | None: keyed losses (e.g. ``{"action_loss": ...}``).
                Returns ``None`` when this framework does not support the
                incoming dataloader tag so the trainer can ``continue``.
        """
        if not self.supports_training_tag(tag):
            return None

        scale = (loss_scale or {}).get(tag, 1.0)

        if tag == "vla":
            out = self.forward(batch)
        elif tag == "vlm":
            out = self.forward_vlm(batch)
        else:
            return None

        # Apply loss scale and filter to Tensor values only
        return {k: v * scale for k, v in out.items() if isinstance(v, torch.Tensor)}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: str,
        **kwargs,
    ) -> None:
        """
        Restore a model instance from a saved checkpoint.

        Workflow:
            1. Resolve checkpoint path
            2. Load config + dataset normalization statistics
            3. Build model with loaded config
            4. Load state_dict strictly (reports missing/unexpected keys)
            5. Attach normalization stats for later un-normalization

        Args:
            pretrained_checkpoint: Path to .pt file inside run/checkpoints directory.
            **kwargs: Extra constructor overrides passed to subclass.

        Returns:
            baseframework: Instantiated model (left on CPU; caller decides device).

        Raises:
            RuntimeError: If state_dict key mismatch occurs under strict=True.
            FileNotFoundError: If underlying files are missing (surfaced earlier).
        """
        pretrained_checkpoint = Path(pretrained_checkpoint)
        model_config, norm_stats = read_mode_config(pretrained_checkpoint)  # read config and norm_stats

        config = dict_to_namespace(model_config)
        model_config = config
        model_config.trainer.pretrained_checkpoint = None
        if getattr(model_config.framework, "name", None) == "WebVLAPaliGemma" and hasattr(model_config.framework, "web_vla"):
            # The StarVLA checkpoint loaded below is authoritative at inference time.
            model_config.framework.web_vla.pretrained_checkpoint = None
            if getattr(model_config.framework, "name", None) == "WebVLAPaliGemma":
                model_config.framework.web_vla.action_pretrained_checkpoint = None
                model_config.framework.web_vla.skip_vlm_pretrained_weights = True
        if getattr(model_config.framework, "name", None) == "WebVLAPaliGemma" and hasattr(model_config.framework, "web_vla"):
            base_vlm = getattr(model_config.framework.web_vla, "base_vlm", None) or _PALIGEMMA_MODEL_ID
            resolved_base_vlm = _resolve_paligemma_base_vlm(base_vlm)
            if resolved_base_vlm != getattr(model_config.framework.web_vla, "base_vlm", None):
                logger.info(
                    "Using local PaliGemma base_vlm snapshot for inference: %s",
                    resolved_base_vlm,
                )
                model_config.framework.web_vla.base_vlm = resolved_base_vlm
        
        FrameworkModel = build_framework(cfg=model_config)
        # set for action un-norm
        FrameworkModel.norm_stats = norm_stats
        # Load from Checkpoint (Custom --> should load both *projector* and *llm* weights)
        if pretrained_checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file

            model_state_dict = load_file(str(pretrained_checkpoint))
        else:
            model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
        # logger.info(f"Loading model weights from `{pretrained_checkpoint}`")
        model_keys = set(FrameworkModel.state_dict().keys())
        checkpoint_keys = set(model_state_dict.keys())
        stale_geometry_keys = {
            key for key in (checkpoint_keys - model_keys)
            if key.startswith("action_model.geometry.")
        }
        if stale_geometry_keys:
            logger.warning(
                "Dropping %d stale disabled-geometry checkpoint keys that are not present "
                "in the current model config.",
                len(stale_geometry_keys),
            )
            model_state_dict = {
                key: value for key, value in model_state_dict.items()
                if key not in stale_geometry_keys
            }
            checkpoint_keys = set(model_state_dict.keys())
        remap_state_dict = getattr(FrameworkModel, "_remap_pretrained_state_dict", None)
        if callable(remap_state_dict):
            model_state_dict = remap_state_dict(model_state_dict)
            checkpoint_keys = set(model_state_dict.keys())
        try:
            FrameworkModel.load_state_dict(model_state_dict, strict=True)
        except RuntimeError as e:
            # must keep all keys matched
            common_keys = model_keys.intersection(checkpoint_keys)
            missing_keys = model_keys - common_keys
            unexpected_keys = checkpoint_keys - common_keys
            if missing_keys:
                logger.warning(f"Missing keys in state_dict: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in state_dict: {unexpected_keys}")

            raise e

        # **ensure model is on GPU**
        FrameworkModel = FrameworkModel
        return FrameworkModel
