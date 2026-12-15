# Web-VLA

- **RoboTwin 2.0 Post-Training & Evaluation Code:** [`https://github.com/fffstrong/webvla-robotwin`](https://github.com/fffstrong/webvla-robotwin)
- **RoboTwin 2.0 Checkpoints (`sft_before/` & `sft_after/`):** [`https://huggingface.co/fffstrong/weights`](https://huggingface.co/fffstrong/weights)

---

## Overview

The generalization capability of generalist Vision-Language-Action (VLA) models remains bottlenecked by the scale and diversity of manipulation data: robot-aligned data sources—such as teleoperation, handheld collection devices, and dedicated egocentric recordings—facilitate domain alignment but are constrained by collection cost and scene coverage, whereas open Internet videos offer abundant objects, environments, and skills yet consist predominantly of uncontrolled third-person footage.

**Web-VLA** systematically investigates harnessing in-the-wild Internet videos rich in third-person viewpoints as effective, complementary action pretraining supervision for VLA policies. Using an automated video curation pipeline that performs manipulation clip extraction, 3D hand motion estimation, quality filtering, and distribution rebalancing, Web-VLA distills explicit action supervision from large-scale in-the-wild Internet footage. Operating within a unified state-action space, Web-VLA follows a staged training paradigm: large-scale action pretraining on curated Internet videos, heterogeneous mid-training across open-source egocentric human, real-robot, and simulation trajectories to bridge toward physical robot control, and downstream task adaptation. Even on top of large-scale egocentric human and robot data, Internet pretraining dominated by third-person videos yields substantial complementary performance gains across viewpoint and embodiment gaps.

On **RoboTwin 2.0** (`50` bimanual tasks, Standard Track pure-RGB `demo_clean` co-training), Web-VLA achieves **`76.22%` (`3,811 / 5,000`)** mean success rate on **Clean → Random (`C2R`)**—ranking first among evaluated VLA methods—together with **`85.10%` (`4,255 / 5,000`)** on **Clean → Clean (`C2C`)** and **`80.66%` (`8,066 / 10,000`)** overall mean success rate, while also demonstrating strong real-world out-of-distribution generalization across tabletop robotic arm and dexterous hand platforms.

---

## Architecture Overview

Web-VLA pairs a **PaliGemma-2-3B** multimodal vision-language backbone with a **DiT-B** diffusion action transformer within a unified multi-embodiment state-action space:

- **Vision-Language Backbone (`PaliGemma-2-3B`):** Jointly encodes synchronized multi-view RGB observations and natural-language task instructions into multimodal spatial-semantic conditioning representations.
- **Diffusion Action Head (`DiT-B`):** Conditioned on the vision-language representations and robot proprioceptive states, a multi-embodiment Diffusion Transformer predicts continuous multi-step action chunks via deterministic DDIM sampling for closed-loop control.

---

## RoboTwin 2.0 Post-Training, Results & Checkpoints

Starting from the pre-SFT checkpoint (`sft_before/pytorch_model.pt`), a single multi-task policy is post-trained exclusively on the `2,500` official RoboTwin 2.0 `demo_clean` demonstrations (`50` tasks × `50` episodes, RGB observations only, without depth, point clouds, or simulator-privileged states) across **8 GPUs in `bfloat16` with per-GPU batch size `4` (global batch size `32`) for `100,000` steps (`save_interval = 10,000`), selecting the `90,000`-step checkpoint (`sft_after/`) for evaluation**. Closed-loop evaluation is conducted across all `50` tasks with `100` trials per task in each split (`10,000` trials total; `aloha_agilex`, scene seed `0`, `instruction_type = unseen`, model inference seed `45` for `C2C` and `44` for `C2R`, predicted action horizon `50` / execution horizon `16`, `20`-step DDIM):

| Checkpoint | Clean → Clean (`C2C`) | Clean → Random (`C2R`) | Mean of `C2C` and `C2R` |
| :--- | :---: | :---: | :---: |
| **Web-VLA (`sft_after`, 90k steps)** | `85.10%` (`4,255 / 5,000`) | `76.22%` (`3,811 / 5,000`) | **`80.66%` (`8,066 / 10,000`)** |

Full 50-task breakdown: [`results/evaluation_results.md`](../results/evaluation_results.md) · [`results/evaluation_results.json`](../results/evaluation_results.json) · [`results/evaluation_results.csv`](../results/evaluation_results.csv).

| Released Artifact (`fffstrong/weights`) | Description |
| :--- | :--- |
| `sft_before/pytorch_model.pt` | Pre-SFT checkpoint used as the initialization for 8-GPU RoboTwin 2.0 `demo_clean` post-training. |
| `sft_after/` | Post-trained `90,000`-step RoboTwin 2.0 checkpoint (`checkpoints/pytorch_model.pt`, `config.yaml`, `dataset_statistics.json`) used for `C2C` and `C2R` evaluation. |

---

## Usage Guide

### 1. Environment Installation (Conda)

```bash
git clone https://github.com/fffstrong/webvla-robotwin.git
cd webvla-robotwin

conda create -n web-vla python=3.10 ffmpeg -c conda-forge -y
conda activate web-vla
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Download Checkpoints

```bash
# Download post-SFT evaluation checkpoint (`weights/sft_after/`) only:
python scripts/download_weights.py --target eval

# Or download both pre-SFT (`weights/sft_before/`) and post-SFT (`weights/sft_after/`) checkpoints:
python scripts/download_weights.py --target sft
```

### 3. RoboTwin 2.0 `demo_clean` Post-Training (8 GPUs, Batch Size 4×8=32, 100k Steps → Evaluate 90k)

```bash
# Download & extract official RoboTwin 2.0 `demo_clean.zip` archives from `TianxingChen/RoboTwin2.0`:
python scripts/download_robotwin_clean.py --output-root data/RoboTwin2.0_raw --tasks all

# Convert official `demo_clean` HDF5 trajectories (50 tasks x 50 episodes) to LeRobot v2.0:
python scripts/convert_robotwin_clean_to_lerobot.py \
    --raw-root data/RoboTwin2.0_raw \
    --output-root data/RoboTwin_LeRobot \
    --task-config demo_clean \
    --tasks all \
    --max-episodes 50

# Launch 8-GPU BF16 post-training (saves every 10k steps up to 100k; select `steps_90000_pytorch_model.pt`):
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_robotwin_clean.sh
```

### 4. Closed-Loop Evaluation (RoboTwin 2.0 + XPolicyLab)

```bash
cp -r xpolicylab/policy/Web_VLA /path/to/RoboTwin/XPolicyLab/policy/Web_VLA

# Single-task evaluation via XPolicyLab (`unseen` instructions; Clean -> seed 45, Randomized -> seed 44):
cd /path/to/RoboTwin/XPolicyLab/policy/Web_VLA
WEBVLA_TASK_CONFIG=demo_clean WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

WEBVLA_TASK_CONFIG=demo_randomized WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

# Full 50-task evaluation via RoboTwin 2.0 official multitask scheduler (`scripts/eval_policy.sh`):
cd /path/to/RoboTwin
for setting in demo_clean demo_randomized; do
  WEBVLA_TASK_CONFIG="$setting" bash scripts/eval_policy.sh multitask \
    --config env_cfg/eval/all_tasks.yml \
    --policy-name Web_VLA --ckpt-name sft_after --bench-name RoboTwin \
    --env-cfg-type aloha_agilex --policy-conda-env web-vla \
    --eval-env-conda-env RoboTwin --task-config "$setting" \
    --test-num 100 --instruction-type unseen --seed 0 --num-workers 1
done
```

---

## Technical Report & License

Our forthcoming full technical report will provide a comprehensive analysis of the curation pipeline, training stages, and real-world evaluations. Code and checkpoints in this release are provided under the **Apache-2.0 License**.
