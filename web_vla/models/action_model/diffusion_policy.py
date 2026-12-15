import torch
from torch import nn

from web_vla.models.action_model import create_diffusion
from web_vla.models.action_model.dit import DEFAULT_INPUT_VALUE_ABS_MAX, DiT, sanitize_model_input
from . import gaussian_diffusion as gd


def DiT_T(**kwargs):
    return DiT(depth=3, hidden_size=256, num_heads=4, **kwargs)


def DiT_S(**kwargs):
    return DiT(depth=6, hidden_size=384, num_heads=4, **kwargs)


def DiT_M(**kwargs):
    return DiT(depth=12, hidden_size=384, num_heads=6, **kwargs)


def DiT_B(**kwargs):
    return DiT(depth=12, hidden_size=768, num_heads=12, **kwargs)


def DiT_L(**kwargs):
    return DiT(depth=24, hidden_size=1024, num_heads=16, **kwargs)


DiT_models = {"DiT-S": DiT_S, "DiT-M": DiT_M, "DiT-B": DiT_B, "DiT-T": DiT_T, "DiT-L": DiT_L}


class DiffusionPolicy(nn.Module):
    def __init__(
        self,
        token_size,
        model_type="DiT-B",
        in_channels=192,
        future_action_window_size=16,
        past_action_window_size=0,
        use_state=None,
        action_type="angle",
        diffusion_steps=100,
        state_dim=None,
        input_value_abs_max=DEFAULT_INPUT_VALUE_ABS_MAX,
        num_condition_tokens=1,
        num_embodiments=0,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.diffusion_steps = diffusion_steps
        self.diffusion = create_diffusion(
            timestep_respacing="",
            noise_schedule="squaredcos_cap_v2",
            diffusion_steps=self.diffusion_steps,
            sigma_small=True,
            learn_sigma=False,
        )
        self.ddim_diffusion = None
        learn_sigma = self.diffusion.model_var_type in [gd.ModelVarType.LEARNED, gd.ModelVarType.LEARNED_RANGE]
        self.past_action_window_size = past_action_window_size
        self.future_action_window_size = future_action_window_size
        self.use_state = use_state
        self.action_type = action_type
        self.input_value_abs_max = float(input_value_abs_max)
        self.loss_components = {"action_slots": (0, in_channels, 1.0)}
        self.net = DiT_models[model_type](
            token_size=token_size,
            action_dim=in_channels,
            class_dropout_prob=0.1,
            learn_sigma=learn_sigma,
            future_action_window_size=future_action_window_size,
            past_action_window_size=past_action_window_size,
            use_state=use_state,
            state_dim=state_dim,
            input_value_abs_max=self.input_value_abs_max,
            num_condition_tokens=num_condition_tokens,
            num_embodiments=num_embodiments,
        )

    def loss(self, x, z, x_mask, state=None, state_mask=None, embodiment_ids=None, **kwargs):
        x_mask_bool = x_mask.to(torch.bool)
        x = sanitize_model_input(x, self.input_value_abs_max)
        x = torch.where(x_mask_bool, x, torch.zeros_like(x))
        z = sanitize_model_input(z, self.input_value_abs_max)
        if state is not None:
            state = sanitize_model_input(state, self.input_value_abs_max)
        if state_mask is not None:
            state_mask = state_mask.to(torch.bool)

        noise = torch.randn_like(x)
        timestep = torch.randint(0, self.diffusion.num_timesteps, (x.size(0),), device=x.device)

        x_t = self.diffusion.q_sample(x, timestep, noise)
        x_t = torch.where(x_mask_bool, x_t, torch.zeros_like(x_t))
        x_t = torch.cat([x_t, x_mask_bool.to(x_t.dtype)], dim=2)

        noise_pred = self.net(x_t, timestep, z, state, state_mask, embodiment_ids=embodiment_ids)
        assert noise_pred.shape == noise.shape == x.shape

        square_delta = (noise_pred - noise) ** 2 * x_mask
        valid_count = x_mask.sum(dim=(1, 2))
        per_sample = square_delta.sum(dim=(1, 2)) / valid_count.clamp_min(1)
        valid_samples = valid_count > 0
        loss = (per_sample * valid_samples).sum() / valid_samples.sum().clamp_min(1)
        return {"loss": loss}

    def sample(
        self,
        action_features,
        cfg_scale,
        current_state,
        current_state_mask,
        use_ddim,
        num_ddim_steps,
        action_masks,
        embodiment_ids=None,
    ):
        B = action_features.shape[0]
        noise = torch.randn(
            B,
            self.future_action_window_size + 1,
            self.in_channels,
            device=action_features.device,
        )
        x_mask = action_masks.to(action_features.device)

        using_cfg = cfg_scale > 1.0
        if using_cfg:
            noise = torch.cat([noise, noise], 0)
            uncondition = self.net.z_embedder.uncondition.unsqueeze(0).expand(B, -1, -1)
            z = torch.cat([action_features, uncondition], 0)
            if self.use_state == "DiT":
                model_kwargs = dict(
                    z=z,
                    x_mask=x_mask,
                    cfg_scale=cfg_scale,
                    state=current_state,
                    state_mask=current_state_mask,
                )
            else:
                model_kwargs = dict(z=z, x_mask=x_mask, cfg_scale=cfg_scale)
            sample_fn = self.net.forward_with_cfg
        else:
            z = action_features
            if self.use_state == "DiT":
                model_kwargs = dict(z=z, x_mask=x_mask, state=current_state, state_mask=current_state_mask)
            else:
                model_kwargs = dict(z=z, x_mask=x_mask)
            sample_fn = self.net.forward

        model_kwargs["embodiment_ids"] = embodiment_ids
        if use_ddim and num_ddim_steps is not None:
            if self.ddim_diffusion is None:
                self.create_ddim(ddim_step=num_ddim_steps)
            samples = self.ddim_diffusion.ddim_sample_loop(
                sample_fn,
                noise.shape,
                noise,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=action_features.device,
                eta=0.0,
            )
        else:
            samples = self.diffusion.p_sample_loop(
                sample_fn,
                noise.shape,
                noise,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=action_features.device,
            )
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)
        return samples

    def create_ddim(self, ddim_step=10):
        self.ddim_diffusion = create_diffusion(
            timestep_respacing="ddim" + str(ddim_step),
            noise_schedule="squaredcos_cap_v2",
            diffusion_steps=self.diffusion_steps,
            sigma_small=True,
            learn_sigma=False,
        )
        return self.ddim_diffusion
