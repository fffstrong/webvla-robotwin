import os
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, list_repo_files

import web_vla.models.vla as vla


def build_vla(configs):
    model_fn = getattr(vla, configs["vla_name"])
    return model_fn(
        configs=configs,
        train_setup_configs=configs.get("train_setup", {"freeze_option": "full_finetune"}),
        act_model_configs=configs["action_model"],
        fwd_pred_next_n=configs["fwd_pred_next_n"],
        repeated_diffusion_steps=configs.get("repeated_diffusion_steps", 8),
        use_state=configs["use_state"],
        use_fov=configs.get("use_fov", True),
    )


def load_model(configs):
    model_load_path = configs.get("model_load_path", None)
    model = build_vla(configs=configs)
    if model_load_path is not None:
        if "/" in model_load_path and not os.path.exists(model_load_path):
            repo_files = list_repo_files(repo_id=model_load_path)
            checkpoint_files = [f for f in repo_files if f.startswith("checkpoints/") and f.endswith(".pt")]
            if not checkpoint_files:
                checkpoint_files = [f for f in repo_files if f.endswith(".pt")]
            if not checkpoint_files:
                raise ValueError(f"No .pt checkpoint files found in {model_load_path}")
            checkpoint_path = hf_hub_download(
                repo_id=model_load_path,
                filename=checkpoint_files[0],
                cache_dir=configs.get("hf_cache_dir", None),
            )
        elif os.path.isfile(model_load_path):
            checkpoint_path = model_load_path
        else:
            checkpoint_path = os.path.join(model_load_path, "weights.pt")
        model = load_vla_checkpoint(model, checkpoint_path)
    return model


def _interpolate_positional_embedding(
    src: torch.Tensor,
    dst: torch.Tensor,
    source_prefix_len: int,
    target_prefix_len: int,
) -> torch.Tensor:
    adapted = dst.detach().clone().to(dtype=torch.float32)
    copy_prefix_len = min(source_prefix_len, target_prefix_len)
    adapted[:copy_prefix_len] = src[:copy_prefix_len].to(dtype=torch.float32)
    old_action_pos = src[source_prefix_len:].to(dtype=torch.float32).transpose(0, 1).unsqueeze(0)
    new_action_len = dst.shape[0] - target_prefix_len
    if old_action_pos.shape[-1] == 1:
        new_action_pos = old_action_pos.expand(-1, -1, new_action_len)
    else:
        new_action_pos = F.interpolate(old_action_pos, size=new_action_len, mode="linear", align_corners=True)
    adapted[target_prefix_len:] = new_action_pos.squeeze(0).transpose(0, 1)
    return adapted.to(dtype=dst.dtype)


def load_vla_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    key = "act_model.net.positional_embedding"
    model_state = model.state_dict()
    if key in checkpoint and key in model_state and tuple(checkpoint[key].shape) != tuple(model_state[key].shape):
        act_net = getattr(getattr(model, "act_model", None), "net", None)
        prefix_len = 2 if getattr(act_net, "use_state", None) == "DiT" else 1
        checkpoint[key] = _interpolate_positional_embedding(
            checkpoint[key], model_state[key], prefix_len, prefix_len
        )
    model.load_state_dict(checkpoint, strict=True)
    return model
