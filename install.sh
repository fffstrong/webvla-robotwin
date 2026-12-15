#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${1:-web-vla}"

if [[ -x "${ENV_NAME}" && -f "${ENV_NAME}" ]]; then
    PY="${ENV_NAME}"
elif command -v conda >/dev/null 2>&1 && [[ "${USE_CURRENT_PYTHON:-0}" != "1" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        conda create -y -n "${ENV_NAME}" python=3.10 ffmpeg -c conda-forge
    fi
    conda activate "${ENV_NAME}"
    PY="python"
else
    PY="${PYTHON:-python3}"
fi

"${PY}" -m pip install --upgrade pip
if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
    "${PY}" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi
"${PY}" -m pip install -r "${REPO_ROOT}/requirements.txt"
"${PY}" -m pip install -e "${REPO_ROOT}" --no-deps
echo "[install] Web-VLA installed successfully using $(${PY} -c 'import sys; print(sys.executable)')."
