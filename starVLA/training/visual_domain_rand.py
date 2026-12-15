"""RGB visual domain randomization (photometric, channel-style, and Fourier amplitude jitter) for Clean SFT."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy import fft


class VisualDomainRandomizer:
    def __init__(self, config: dict, seed: int) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        cv2.setNumThreads(1)

    def photometric(self, image: Image.Image) -> np.ndarray:
        cfg = self.cfg["photometric"]
        rng = self.rng
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        rgb *= rng.uniform(1.0 - cfg["brightness"], 1.0 + cfg["brightness"])
        center = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean()
        rgb = (rgb - center) * rng.uniform(1.0 - cfg["contrast"], 1.0 + cfg["contrast"]) + center
        hsv = cv2.cvtColor(rgb.clip(0.0, 1.0), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + 360.0 * rng.uniform(-cfg["hue"], cfg["hue"])) % 360.0
        hsv[..., 1] = (hsv[..., 1] * rng.uniform(1.0 - cfg["saturation"], 1.0 + cfg["saturation"])).clip(0.0, 1.0)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).clip(0.0, 1.0)
        rgb **= rng.uniform(*cfg["gamma"])
        rgb *= 2.0 ** rng.uniform(*cfg["exposure"])
        temperature = rng.uniform(-cfg["color_temperature"], cfg["color_temperature"])
        rgb *= np.array([1.0 + temperature, 1.0, 1.0 - temperature], dtype=np.float32)
        if rng.random() < cfg["blur_prob"]:
            sigma = rng.uniform(*cfg["blur_sigma"])
            if sigma > 1e-4:
                rgb = cv2.GaussianBlur(rgb, (0, 0), sigma)
        rgb += cfg["gaussian_noise_std"] * rng.standard_normal(rgb.shape, dtype=np.float32)
        return rgb.clip(0.0, 1.0)

    def style(self, rgb: np.ndarray, cfg: dict) -> np.ndarray:
        target_mean = self.rng.uniform(*cfg["target_mean"], size=3).astype(np.float32)
        target_std = self.rng.uniform(*cfg["target_std"], size=3).astype(np.float32)
        strength = self.rng.uniform(*cfg["strength"])
        mean = rgb.mean(axis=(0, 1))
        std = rgb.std(axis=(0, 1)).clip(1e-5, None)
        styled = (rgb - mean) * (target_std / std) + target_mean
        return (rgb + strength * (styled - rgb)).clip(0.0, 1.0)

    def fourier(self, rgb: np.ndarray, cfg: dict) -> np.ndarray:
        h, w = rgb.shape[:2]
        lo, hi = cfg["amp_jitter"]
        gains = self.rng.uniform(lo, hi, size=rgb.shape).astype(np.float32)
        n = int(cfg["envelope_grid"])
        coarse = self.rng.uniform(-1.0, 1.0, size=(n, n, 3)).astype(np.float32)
        envelope = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_LINEAR)
        gains *= 1.0 + self.rng.uniform(*cfg["envelope_strength"]) * envelope
        # Conjugate frequencies receive identical real gain so spatial phase is preserved.
        gains = (gains + np.roll(gains[::-1, ::-1], (1, 1), axis=(0, 1))) * 0.5
        spectrum = fft.rfft2(rgb, axes=(0, 1))
        spectrum *= gains[:, : w // 2 + 1]
        return fft.irfft2(spectrum, s=(h, w), axes=(0, 1)).clip(0.0, 1.0)

    def __call__(self, images):
        if self.rng.random() >= self.cfg["p"]:
            return images
        output = []
        for image in images:
            rgb = self.photometric(image)
            for name, transform in (("style", self.style), ("fourier", self.fourier)):
                sub_cfg = self.cfg[name]
                if sub_cfg["enabled"] and self.rng.random() < sub_cfg["p"]:
                    rgb = transform(rgb, sub_cfg)
            output.append(Image.fromarray(np.rint(rgb * 255.0).astype(np.uint8)))
        return output


def install_domain_randomization(cfg, rank: int = 0) -> None:
    import torch
    from omegaconf import OmegaConf
    from starVLA.model.framework.VLM4A.WebVLAPaliGemma import WebVLA_PaliGemma_Framework

    aug_cfg = getattr(cfg.framework, "image_augmentation", None)
    if aug_cfg is None or not bool(aug_cfg.get("enabled", False)):
        return
    if str(aug_cfg.get("style", "")) != "domain_rand":
        return

    recipe = OmegaConf.to_container(aug_cfg.domain_rand, resolve=True)
    transform = VisualDomainRandomizer(recipe, int(cfg.seed) + 100003 * int(rank))

    def training_images(model, images):
        if model.training and torch.is_grad_enabled():
            return transform(images)
        return images

    WebVLA_PaliGemma_Framework._maybe_augment_images = training_images
