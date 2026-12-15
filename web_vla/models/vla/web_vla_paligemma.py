from typing import Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from web_vla.models.vlm_builder import build_vlm
from web_vla.utils.overwatch import initialize_overwatch
from web_vla.utils.tensor_utils import move_masked_to_left, move_masked_to_left_ids

overwatch = initialize_overwatch(__name__)


class WebVLA_Paligemma(nn.Module):
    def __init__(
        self,
        configs,
        train_setup_configs=None,
        act_model_configs=None,
        fwd_pred_next_n=1,
        repeated_diffusion_steps: int = 8,
        use_state="DiT",
        use_fov=True,
        use_bf16=False,
        **kwargs,
    ):
        super().__init__()
        self.configs = configs
        self.train_setup_configs = train_setup_configs
        self.act_model_configs = act_model_configs
        self.use_state = use_state
        self.use_fov = use_fov
        self.use_bf16 = use_bf16
        self.repeated_diffusion_steps = repeated_diffusion_steps
        self.past_action_window_size = 0
        self.chunk_size = self.configs.get("fwd_pred_next_n", 16)
        self.future_action_window_size = self.chunk_size - 1
        self.action_type = self.configs["train_dataset"].get("action_type", "angle")
        self.action_input_value_abs_max = float(self.configs.get("action_input_value_abs_max", 1.0e4))

        self.tokenizer, self.backbone = self._init_backbone()
        self.act_model = self._init_act_model()

        if self.use_state == "VLM":
            self.state_and_mask_dim = 2 * self.configs["state_encoder"]["state_dim"]
            self.vlm_state_encoder = self._init_state_encoder()

        if self.use_fov:
            self.fov_encoder = self._init_fov_encoder()

        self.cognition_token_id = self.configs.get("cognition_token_id", 10)
        if self.configs.get("untied_cognition_token", True):
            init_id = self.configs.get("cognition_token_init_id", None)
            if init_id is None:
                init_id = self.cognition_token_id
            ebd = self.model.get_input_embeddings().weight.data[init_id]
            self.cognition_token = nn.Parameter(ebd.clone())
        else:
            self.cognition_token = None

    def _init_backbone(self):
        processor, model = build_vlm(self.configs["vlm"])
        self.processor = processor
        self.tokenizer = self.processor.tokenizer
        return self.tokenizer, model

    def _init_fov_encoder(self):
        from web_vla.utils.nn_utils import MLPProjector

        mlp = MLPProjector(2, self.hidden_size)
        nn.init.normal_(mlp.projector[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[0].bias, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].bias, mean=0.0, std=0.02)
        return mlp

    def _init_state_encoder(self):
        from web_vla.utils.nn_utils import MLPProjector

        mlp = MLPProjector(self.state_and_mask_dim, self.hidden_size)
        nn.init.normal_(mlp.projector[0].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].weight, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[0].bias, mean=0.0, std=0.02)
        nn.init.normal_(mlp.projector[2].bias, mean=0.0, std=0.02)
        return mlp

    def _init_act_model(self):
        from web_vla.models.action_model.diffusion_policy import DiffusionPolicy

        action_head = DiffusionPolicy(
            model_type=self.act_model_configs.get("model_type", "DiT-B"),
            token_size=self.act_model_configs.get("token_size", -1),
            in_channels=self.act_model_configs.get("action_dim", 192),
            future_action_window_size=self.future_action_window_size,
            past_action_window_size=self.past_action_window_size,
            use_state=self.use_state,
            action_type=self.action_type,
            state_dim=self.configs["state_encoder"]["state_dim"] if self.use_state == "DiT" else None,
            num_embodiments=int(self.configs.get("num_embodiments", 0)),
        )
        for param in action_head.parameters():
            assert param.dtype == torch.float32, f"Diffusion action model parameter must be fp32: {param.dtype}"
        return action_head

    def trainable_params_setup(self):
        model = self.model
        model.config.use_cache = False
        freeze_opt = self.train_setup_configs.get("freeze_option", "full_finetune")

        if freeze_opt == "full_finetune":
            model.requires_grad_(True)
            self.vision_tower.requires_grad_(True)
            self.word_embedding.requires_grad_(True)
        elif freeze_opt == "only_head_and_token":
            model.requires_grad_(False)
            self.vision_tower.requires_grad_(False)
            self.word_embedding.requires_grad_(False)
        elif freeze_opt == "freeze_vision_encoder":
            model.requires_grad_(True)
            self.vision_tower.requires_grad_(False)
            self.word_embedding.requires_grad_(True)
        elif freeze_opt == "freeze_vision_and_word_embedding":
            model.requires_grad_(True)
            self.vision_tower.requires_grad_(False)
            self.word_embedding.requires_grad_(False)

        if self.act_model is not None:
            self.act_model.requires_grad_(True)
        if self.use_state == "VLM":
            self.vlm_state_encoder.requires_grad_(True)
        if self.use_fov:
            self.fov_encoder.requires_grad_(True)
        if self.cognition_token is not None:
            self.cognition_token.requires_grad_(True)

    @property
    def image_processor(self):
        return self.model.processor

    @property
    def hidden_size(self):
        return self.model.config.text_config.hidden_size

    @property
    def word_embedding(self):
        return self.model.language_model.model.embed_tokens

    @property
    def text_tower(self):
        return self.model.language_model.model

    @property
    def vision_tower(self):
        return self.model.vision_tower

    @property
    def model(self):
        return self.backbone

    def _forward_text_features(self, vlm_inputs, *, use_cache: bool):
        return self.model.language_model(
            past_key_values=None,
            use_cache=use_cache,
            output_hidden_states=True,
            num_logits_to_keep=1,
            **vlm_inputs,
        )

    def _forward_act_model(
        self,
        vlm_features: torch.Tensor,
        action_labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cognition_mask: Optional[torch.BoolTensor] = None,
        action_masks: Optional[torch.BoolTensor] = None,
        current_state: Optional[torch.FloatTensor] = None,
        current_state_mask: Optional[torch.BoolTensor] = None,
        mode: str = "train",
        repeated_diffusion_steps: int = 1,
        cfg_scale: float = 5.0,
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        embodiment_ids: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        B = vlm_features.shape[0]
        action_features = self.extract_cognition_token(vlm_features, attention_mask, cognition_mask)
        model_dtype = next(self.act_model.net.parameters()).dtype
        action_features = action_features.to(model_dtype)

        action_features_repeated = (
            action_features.unsqueeze(0)
            .repeat(repeated_diffusion_steps, 1, 1, 1)
            .view(B * repeated_diffusion_steps, 1, action_features.shape[-1])
        )
        action_masks_repeated = (
            action_masks.unsqueeze(0)
            .repeat(repeated_diffusion_steps, 1, 1, 1)
            .view(B * repeated_diffusion_steps, action_masks.shape[1], action_masks.shape[2])
        )
        embodiment_ids_repeated = None if embodiment_ids is None else embodiment_ids.repeat(repeated_diffusion_steps)

        if self.use_state == "DiT":
            current_state_repeated = (
                current_state.unsqueeze(0)
                .repeat(repeated_diffusion_steps, 1, 1)
                .view(B * repeated_diffusion_steps, 1, current_state.shape[1])
            )
            current_state_mask_repeated = (
                current_state_mask.unsqueeze(0)
                .repeat(repeated_diffusion_steps, 1, 1)
                .view(B * repeated_diffusion_steps, 1, current_state_mask.shape[1])
            )
        else:
            current_state_repeated = None
            current_state_mask_repeated = None

        if mode == "train":
            actions_repeated = (
                action_labels.unsqueeze(0)
                .repeat(repeated_diffusion_steps, 1, 1, 1)
                .view(B * repeated_diffusion_steps, action_labels.shape[1], action_labels.shape[2])
            )
            if self.use_state == "DiT":
                action_loss = self.act_model.loss(
                    actions_repeated,
                    action_features_repeated,
                    action_masks_repeated,
                    current_state_repeated,
                    current_state_mask_repeated,
                    embodiment_ids=embodiment_ids_repeated,
                )
            else:
                action_loss = self.act_model.loss(
                    actions_repeated,
                    action_features_repeated,
                    action_masks_repeated,
                    embodiment_ids=embodiment_ids_repeated,
                )
            return None, action_loss

        actions = self.act_model.sample(
            action_features_repeated,
            cfg_scale,
            current_state_repeated,
            current_state_mask_repeated,
            use_ddim,
            num_ddim_steps,
            action_masks_repeated,
            embodiment_ids=embodiment_ids_repeated,
        )
        return actions, None

    def extract_cognition_token(self, output_hs, attention_mask, cognition_mask=None):
        if cognition_mask is not None:
            if cognition_mask.shape != attention_mask.shape:
                raise ValueError(
                    f"cognition_mask shape {tuple(cognition_mask.shape)} != attention_mask {tuple(attention_mask.shape)}"
                )
            counts = cognition_mask.sum(dim=1)
            if not torch.all(counts == 1):
                raise ValueError(f"Expected 1 cognition token per sample, got {counts.detach().cpu().tolist()}")
            cognition_indices = cognition_mask.to(torch.long).argmax(dim=1)
            expanded_indices = cognition_indices.unsqueeze(-1).expand(-1, output_hs.size(-1))
            return output_hs.gather(1, expanded_indices.unsqueeze(1))

        cumulative_sum = attention_mask.cumsum(dim=1)
        last_true_indices = (cumulative_sum == cumulative_sum.max(dim=1, keepdim=True)[0]).float().argmax(dim=1)
        expanded_indices = last_true_indices.unsqueeze(-1).expand(-1, output_hs.size(-1))
        return output_hs.gather(1, expanded_indices.unsqueeze(1))

    def prepare_vlm_input_embeddings(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        current_state_mask: Optional[torch.BoolTensor] = None,
        current_state: Optional[torch.FloatTensor] = None,
        fov: Optional[torch.FloatTensor] = None,
        **kwargs,
    ):
        B = input_ids.shape[0]
        word_embeds = self.model.get_input_embeddings()(input_ids)
        if attention_mask is None:
            input_ids_mask = input_ids.ne(self.tokenizer.pad_token_id)
        else:
            input_ids_mask = attention_mask.to(input_ids.device, dtype=torch.bool)

        image_token_mask = (input_ids == self.model.config.image_token_index) & input_ids_mask

        cog_ids = torch.ones_like(input_ids[:, 0:1]) * self.cognition_token_id
        cog_embeds = self.model.get_input_embeddings()(cog_ids)
        cog_ids_mask = torch.ones_like(cog_ids, dtype=torch.bool)
        if self.cognition_token is not None:
            cog_embeds = self.cognition_token.unsqueeze(0).unsqueeze(0).expand(B, -1, -1)

        embeds_list = [word_embeds]
        masks_list = [input_ids_mask]
        image_token_masks_list = [image_token_mask]
        num_additional_tokens = 0

        if self.use_state == "VLM":
            current_state = current_state * current_state_mask.to(current_state.dtype)
            state_embeds = self.vlm_state_encoder(
                torch.cat([current_state, current_state_mask.to(current_state.dtype)], dim=1)
            )
            state_ids_mask = torch.ones((B, 1), dtype=torch.bool, device=input_ids_mask.device)
            embeds_list.append(state_embeds.unsqueeze(1))
            masks_list.append(state_ids_mask)
            image_token_masks_list.append(torch.zeros_like(state_ids_mask, dtype=torch.bool))
            num_additional_tokens += 1

        if self.use_fov:
            fov_embeds = self.fov_encoder(fov)
            fov_ids_mask = torch.ones((B, 1), dtype=torch.bool, device=input_ids_mask.device)
            embeds_list.append(fov_embeds.unsqueeze(1))
            masks_list.append(fov_ids_mask)
            image_token_masks_list.append(torch.zeros_like(fov_ids_mask, dtype=torch.bool))
            num_additional_tokens += 1

        embeds_list.append(cog_embeds)
        masks_list.append(cog_ids_mask)
        image_token_masks_list.append(torch.zeros_like(cog_ids_mask, dtype=torch.bool))
        cognition_list_index = len(embeds_list) - 1
        num_additional_tokens += 1

        inputs_embeds = torch.cat(embeds_list, dim=1)
        inputs_masks = torch.cat(masks_list, dim=1)
        image_token_mask = torch.cat(image_token_masks_list, dim=1)

        cognition_mask = torch.zeros_like(inputs_masks, dtype=torch.bool)
        cognition_offset = sum(item.shape[1] for item in masks_list[:cognition_list_index])
        cognition_mask[:, cognition_offset : cognition_offset + cog_ids_mask.shape[1]] = True

        additional_tokens = torch.full(
            (B, num_additional_tokens), self.cognition_token_id, dtype=input_ids.dtype, device=input_ids.device
        )
        input_ids = torch.cat([input_ids, additional_tokens], dim=1)

        packed_source_mask = inputs_masks
        inputs_embeds, attention_mask = move_masked_to_left(inputs_embeds, packed_source_mask)
        input_ids, inputs_masks = move_masked_to_left_ids(input_ids, packed_source_mask)
        cognition_mask, _ = move_masked_to_left_ids(cognition_mask.to(torch.long), packed_source_mask, pad_zero=True)
        cognition_mask = cognition_mask.to(torch.bool)
        image_token_mask, _ = move_masked_to_left_ids(
            image_token_mask.to(torch.long), packed_source_mask, pad_zero=True
        )
        image_token_mask = image_token_mask.to(torch.bool)

        cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)
        position_ids = cache_position.unsqueeze(0) + 1

        if pixel_values is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                image_features = self.model.get_image_features(pixel_values)

            special_image_mask = image_token_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            if inputs_embeds[special_image_mask].numel() != image_features.numel():
                raise ValueError(
                    f"Image token mismatch: {torch.sum(image_token_mask)} text image tokens vs "
                    f"{image_features.shape[0] * image_features.shape[1]} image embeddings."
                )
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(special_image_mask, image_features)

        causal_mask = self._update_causal_mask(
            attention_mask,
            None,
            cache_position,
            input_ids,
            inputs_embeds,
            is_training=False,
        )
        causal_mask = self._mask_padding_keys(causal_mask, attention_mask)
        return (
            {
                "attention_mask": causal_mask,
                "position_ids": position_ids,
                "inputs_embeds": inputs_embeds,
                "cache_position": cache_position,
            },
            inputs_masks,
            cognition_mask,
        )

    def prepare_vlm_features(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        current_state_mask: Optional[torch.BoolTensor] = None,
        current_state: Optional[torch.FloatTensor] = None,
        fov: Optional[torch.FloatTensor] = None,
        use_cache: bool = False,
        **kwargs,
    ):
        vlm_inputs, inputs_masks, cognition_mask = self.prepare_vlm_input_embeddings(
            pixel_values,
            input_ids,
            attention_mask,
            current_state_mask,
            current_state,
            fov,
            **kwargs,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            outputs = self._forward_text_features(vlm_inputs, use_cache=use_cache)
        return outputs.hidden_states[-1], inputs_masks, cognition_mask

    def _update_causal_mask(
        self,
        attention_mask,
        token_type_ids,
        cache_position,
        input_ids,
        inputs_embeds,
        *,
        is_training: bool,
    ):
        try:
            return self.model._update_causal_mask(
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                past_key_values=None,
                cache_position=cache_position,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                is_training=is_training,
            )
        except TypeError as exc:
            if "input_ids" not in str(exc) and "inputs_embeds" not in str(exc):
                raise
            return self.model._update_causal_mask(
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                past_key_values=None,
                cache_position=cache_position,
                input_tensor=inputs_embeds,
                is_training=is_training,
            )

    def _mask_padding_keys(self, causal_mask, attention_mask):
        if causal_mask is None or attention_mask is None:
            return causal_mask
        min_dtype = torch.finfo(causal_mask.dtype).min
        mask_length = attention_mask.shape[-1]
        key_padding_mask = ~attention_mask[:, None, None, :].to(torch.bool)
        causal_mask = causal_mask.clone()
        causal_mask[:, :, :, :mask_length] = causal_mask[:, :, :, :mask_length].masked_fill(
            key_padding_mask, min_dtype
        )
        return causal_mask

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_labels: Optional[torch.Tensor] = None,
        action_masks: Optional[torch.BoolTensor] = None,
        current_state_mask: Optional[torch.BoolTensor] = None,
        current_state: Optional[torch.FloatTensor] = None,
        fov: Optional[torch.FloatTensor] = None,
        use_cache: bool = False,
        mode: str = "train",
        **kwargs,
    ):
        assert mode == "train", f"mode {mode} not supported in forward()."
        loss = {}
        action_sample_mask = torch.ones((input_ids.shape[0],), dtype=torch.bool, device=input_ids.device)
        abs_max = self.action_input_value_abs_max

        if action_labels is not None:
            if action_masks is not None:
                action_masks = action_masks.to(torch.bool)
                finite_or_masked = (torch.isfinite(action_labels) & action_labels.abs().le(abs_max)) | ~action_masks
                action_sample_mask = action_sample_mask & finite_or_masked.flatten(1).all(dim=1).to(input_ids.device)
                action_sample_mask = action_sample_mask & action_masks.flatten(1).any(dim=1).to(input_ids.device)
            else:
                finite_and_bounded = torch.isfinite(action_labels) & action_labels.abs().le(abs_max)
                action_sample_mask = action_sample_mask & finite_and_bounded.flatten(1).all(dim=1).to(input_ids.device)
            action_labels = torch.nan_to_num(action_labels, nan=0.0, posinf=abs_max, neginf=-abs_max).clamp(
                -abs_max, abs_max
            )

        if current_state is not None:
            if current_state_mask is not None:
                state_mask_bool = current_state_mask.to(torch.bool)
                finite_or_masked = (torch.isfinite(current_state) & current_state.abs().le(abs_max)) | ~state_mask_bool
                action_sample_mask = action_sample_mask & finite_or_masked.flatten(1).all(dim=1).to(input_ids.device)
            else:
                finite_and_bounded = torch.isfinite(current_state) & current_state.abs().le(abs_max)
                action_sample_mask = action_sample_mask & finite_and_bounded.flatten(1).all(dim=1).to(input_ids.device)
            current_state = torch.nan_to_num(current_state, nan=0.0, posinf=abs_max, neginf=-abs_max).clamp(
                -abs_max, abs_max
            )

        if fov is not None:
            fov = torch.nan_to_num(fov, nan=0.0, posinf=abs_max, neginf=-abs_max).clamp(-abs_max, abs_max)
        if current_state_mask is not None:
            current_state_mask = current_state_mask.to(torch.bool)

        loss["action_candidate_sample_count"] = torch.tensor(
            float(input_ids.shape[0]), device=input_ids.device, dtype=torch.float32
        )
        loss["action_valid_sample_count"] = action_sample_mask.to(input_ids.device, dtype=torch.float32).sum()

        action_loss_masks = (
            action_masks & action_sample_mask.view(-1, 1, 1).to(action_masks.device)
            if action_masks is not None
            else None
        )
        action_state_mask = (
            current_state_mask & action_sample_mask.view(-1, 1).to(current_state_mask.device)
            if current_state_mask is not None
            else None
        )

        output_hs, inputs_masks, cognition_mask = self.prepare_vlm_features(
            pixel_values,
            input_ids,
            attention_mask,
            current_state_mask,
            current_state,
            fov,
            use_cache=use_cache,
            **kwargs,
        )

        if bool(torch.any(action_sample_mask).item()):
            _, action_loss = self._forward_act_model(
                vlm_features=output_hs,
                action_labels=action_labels,
                attention_mask=inputs_masks,
                cognition_mask=cognition_mask,
                action_masks=action_loss_masks,
                current_state=current_state,
                current_state_mask=action_state_mask,
                mode=mode,
                repeated_diffusion_steps=self.repeated_diffusion_steps,
                embodiment_ids=kwargs.get("embodiment_ids"),
            )
            loss.update(action_loss)

        total_loss = sum((v for k, v in loss.items() if "loss" in k), 0)
        loss["loss"] = total_loss if torch.is_tensor(total_loss) else output_hs.sum() * 0.0
        return loss

    def predict_action(
        self,
        image,
        instruction: str,
        current_state,
        current_state_mask,
        use_ddim=True,
        num_ddim_steps=10,
        cfg_scale=5.0,
        action_mask_torch=None,
        fov=None,
        sample_times=1,
        use_cache=False,
    ) -> np.ndarray:
        B = current_state.shape[0]
        assert B == 1, f"Batch size {B} not supported in predict_action."
        device = next(self.parameters()).device

        if isinstance(image, np.ndarray):
            if image.ndim == 3:
                image = Image.fromarray(image)
            elif image.ndim == 4:
                image = [Image.fromarray(im) for im in image]
            else:
                raise ValueError(f"Unsupported image shape: {image.shape}")
        num_images = len(image) if isinstance(image, (list, tuple)) else 1
        prefix = "<image>" * max(1, num_images)
        model_inputs = self.processor(text=prefix + instruction, images=image, return_tensors="pt").to(device)
        pixel_value = model_inputs["pixel_values"].to(device)
        input_ids = model_inputs["input_ids"].to(device)
        if pixel_value.dim() == 5:
            pixel_value = pixel_value.view(-1, *pixel_value.shape[2:])

        if action_mask_torch is None:
            x_mask = torch.ones(B, self.chunk_size, self.act_model.in_channels, device=device, dtype=torch.bool)
        else:
            x_mask = action_mask_torch.to(device)

        attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        current_state_mask = current_state_mask.to(device)
        current_state = current_state.to(device)
        fov = fov.to(device) if fov is not None else None

        output_hs, inputs_masks, cognition_mask = self.prepare_vlm_features(
            pixel_value,
            input_ids,
            attention_mask,
            current_state_mask,
            current_state,
            fov,
            use_cache=use_cache,
        )
        samples, _ = self._forward_act_model(
            vlm_features=output_hs,
            attention_mask=inputs_masks,
            cognition_mask=cognition_mask,
            action_masks=x_mask,
            current_state=current_state,
            current_state_mask=current_state_mask,
            mode="eval",
            repeated_diffusion_steps=sample_times,
            cfg_scale=cfg_scale,
            use_ddim=use_ddim,
            num_ddim_steps=num_ddim_steps,
        )
        return samples.cpu().numpy() * x_mask.cpu().numpy()
