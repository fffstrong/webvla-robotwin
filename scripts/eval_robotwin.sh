#!/usr/bin/env bash
set -euo pipefail

# Official RoboTwin 2.0 + XPolicyLab evaluation helper.
# Syncs `xpolicylab/policy/Web_VLA` into `${ROBOTWIN_PATH}/XPolicyLab/policy/Web_VLA`
# and runs `eval.sh` (single task) or `scripts/eval_policy.sh multitask` (all 50 tasks).
#
# Usage:
#   ROBOTWIN_PATH=/path/to/RoboTwin bash scripts/eval_robotwin.sh <task_name|all> [demo_clean|demo_randomized] [policy_env] [robotwin_env] [gpu_id]

TASK_NAME="${1:-adjust_bottle}"
TASK_CONFIG="${2:-demo_clean}"
POLICY_ENV="${3:-web-vla}"
ROBOTWIN_ENV="${4:-RoboTwin}"
GPU_ID="${5:-0}"
SCENE_SEED="${SCENE_SEED:-0}"
TEST_NUM="${ROBOTWIN_TEST_NUM:-100}"
INSTR_TYPE="${WEBVLA_INSTRUCTION_TYPE:-unseen}"
CKPT_NAME="${WEBVLA_CKPT_NAME:-sft_after}"
ENV_CFG_TYPE="${WEBVLA_ENV_CFG_TYPE:-aloha_agilex}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOTWIN_PATH="${ROBOTWIN_PATH:?Please set ROBOTWIN_PATH=/path/to/RoboTwin}"
XPL_POLICY_DIR="${ROBOTWIN_PATH}/XPolicyLab/policy/Web_VLA"

if [[ ! -d "${ROBOTWIN_PATH}/XPolicyLab" ]]; then
    echo "[eval] Missing ${ROBOTWIN_PATH}/XPolicyLab. Run: bash ${ROBOTWIN_PATH}/scripts/update_xpolicylab.sh" >&2
    exit 1
fi

mkdir -p "${ROBOTWIN_PATH}/XPolicyLab/policy"
rm -rf "${XPL_POLICY_DIR}"
cp -r "${REPO_ROOT}/xpolicylab/policy/Web_VLA" "${XPL_POLICY_DIR}"
export WEBVLA_REPO_ROOT="${REPO_ROOT}"

if [[ "${TASK_NAME}" == "all" ]]; then
    cd "${ROBOTWIN_PATH}"
    WEBVLA_TASK_CONFIG="${TASK_CONFIG}" exec bash scripts/eval_policy.sh multitask \
        --config env_cfg/eval/all_tasks.yml \
        --policy-name Web_VLA \
        --ckpt-name "${CKPT_NAME}" \
        --bench-name RoboTwin \
        --env-cfg-type "${ENV_CFG_TYPE}" \
        --policy-conda-env "${POLICY_ENV}" \
        --eval-env-conda-env "${ROBOTWIN_ENV}" \
        --task-config "${TASK_CONFIG}" \
        --test-num "${TEST_NUM}" \
        --instruction-type "${INSTR_TYPE}" \
        --seed "${SCENE_SEED}" \
        --num-workers 1
else
    cd "${XPL_POLICY_DIR}"
    WEBVLA_TASK_CONFIG="${TASK_CONFIG}" \
    WEBVLA_INSTRUCTION_TYPE="${INSTR_TYPE}" \
    WEBVLA_TEST_NUM="${TEST_NUM}" \
    EVAL_ENV_TYPE=sim \
    exec bash eval.sh RoboTwin "${TASK_NAME}" "${CKPT_NAME}" "${ENV_CFG_TYPE}" joint "${SCENE_SEED}" "${GPU_ID}" "${GPU_ID}" "${POLICY_ENV}" "${ROBOTWIN_ENV}"
fi
