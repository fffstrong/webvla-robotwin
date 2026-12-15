from __future__ import annotations

import copy
import lzma
import os
from pathlib import Path
import shutil
import tempfile
from typing import Optional

import torch

_PALIGEMMA2_MODEL_ID = "google/paligemma2-3b-mix-224"
_PALIGEMMA2_JSON_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def resolve_bundled_paligemma2_assets() -> Optional[Path]:
    """Materialize bundled PaliGemma-2 config/processor/tokenizer metadata without network access."""
    src_dir = Path(__file__).resolve().parents[1] / "assets" / "paligemma2_3b_mix_224"
    tok_xz = src_dir / "tokenizer.json.xz"
    if not src_dir.is_dir() or not tok_xz.is_file():
        return None
    if any(not (src_dir / name).is_file() for name in _PALIGEMMA2_JSON_FILES):
        return None

    candidates = [
        Path.home() / ".cache" / "webvla" / "paligemma2_3b_mix_224",
        Path(tempfile.gettempdir()) / f"webvla_paligemma2_3b_mix_224_{os.getuid()}",
    ]
    for dst_dir in candidates:
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for name in _PALIGEMMA2_JSON_FILES:
                dst_file = dst_dir / name
                if not dst_file.is_file():
                    tmp_file = dst_dir / f".{name}.tmp.{os.getpid()}"
                    shutil.copy2(src_dir / name, tmp_file)
                    os.replace(tmp_file, dst_file)
            dst_tok = dst_dir / "tokenizer.json"
            if not dst_tok.is_file() or dst_tok.stat().st_size < 1_000_000:
                tmp_tok = dst_dir / f".tokenizer.json.tmp.{os.getpid()}"
                with lzma.open(tok_xz, "rb") as f_in, open(tmp_tok, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
                os.replace(tmp_tok, dst_tok)
            return dst_dir
        except OSError:
            continue
    return None


def build_vlm(vlm_config):
    vlm_config = copy.deepcopy(vlm_config)
    model_path = vlm_config.get("pretrained_model_name_or_path")
    model_name = vlm_config.get("name")
    local_files_only = bool(vlm_config.get("local_files_only", False))
    if model_name != "paligemma":
        raise NotImplementedError(f"Unsupported VLM backbone: {model_name!r}")

    from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    skip_pretrained_weights = bool(vlm_config.get("skip_pretrained_weights", False))
    bundled_dir = resolve_bundled_paligemma2_assets()
    use_bundled = bundled_dir is not None and (
        not model_path
        or str(model_path) == _PALIGEMMA2_MODEL_ID
        or (skip_pretrained_weights and not Path(str(model_path)).expanduser().is_dir())
    )
    if skip_pretrained_weights:
        cfg_source = str(bundled_dir) if use_bundled else model_path
        local_only = True if use_bundled else local_files_only
        cfg = PaliGemmaConfig.from_pretrained(cfg_source, local_files_only=local_only)
        from transformers.modeling_utils import no_init_weights

        with no_init_weights():
            model = PaliGemmaForConditionalGeneration(cfg)
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            emb.weight.data.zero_()
        processor = PaliGemmaProcessor.from_pretrained(cfg_source, local_files_only=local_only)
    else:
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map="cpu",
            local_files_only=local_files_only,
        )
        processor = PaliGemmaProcessor.from_pretrained(model_path, local_files_only=local_files_only)

    return processor, model
