#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_YAML="${CONFIG_YAML:-${REPO_ROOT}/configs/robotwin_clean_sft.yaml}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/RoboTwin_LeRobot}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-${REPO_ROOT}/weights/sft_before/pytorch_model.pt}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUM_PROCESSES=$(awk -F',' '{print NF}' <<< "${GPUS}")

if [[ ! -f "${PRETRAINED_CKPT}" ]]; then
    echo "[train] Missing pre-SFT base checkpoint: ${PRETRAINED_CKPT}" >&2
    echo "[train] Run: python scripts/download_weights.py --target sft" >&2
    exit 1
fi

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPUS}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1
export ROBOTWIN_QPOS_NORMALIZATION_MODE=mean_std

cd "${REPO_ROOT}"
exec "${PYTHON:-python}" -m accelerate.commands.launch     --num_processes "${NUM_PROCESSES}"     --num_machines 1     --mixed_precision bf16     --dynamo_backend no     starVLA/training/train_robotwin_sft.py     --config_yaml "${CONFIG_YAML}"     --pretrained_checkpoint "${PRETRAINED_CKPT}"     --data_root_dir "${DATA_ROOT}"     "$@"
