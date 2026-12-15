# Web-VLA — RoboTwin 2.0

Post-training (SFT) and closed-loop evaluation repository for **Web-VLA** on **RoboTwin 2.0** (`50` tasks × `50` `demo_clean` RGB trajectories = `2,500` demonstrations, pure RGB without depth).

- **Technical Report:** [`technical_report/Web_VLA_Technical_Report.pdf`](technical_report/Web_VLA_Technical_Report.pdf) · [`technical_report/TECHNICAL_REPORT.md`](technical_report/TECHNICAL_REPORT.md)
- **Checkpoints (`sft_before/` & `sft_after/`):** [`https://huggingface.co/fffstrong/weights`](https://huggingface.co/fffstrong/weights)
- **Results (`50` Tasks × `100` Trials, `unseen` instructions):** Clean (`C2C`) **`85.10%`** (`4,255/5,000`) · Randomized (`C2R`) **`76.22%`** (`3,811/5,000`) · Mean **`80.66%`** (`8,066/10,000`) — per-task breakdown in [`results/evaluation_results.md`](results/evaluation_results.md)

---

## 1. Environment Installation

```bash
git clone https://github.com/fffstrong/webvla-robotwin.git
cd webvla-robotwin

conda create -n web-vla python=3.10 ffmpeg -c conda-forge -y
conda activate web-vla
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e . --no-deps

# Download evaluation checkpoint (`weights/sft_after/`), or pass `--target sft` to also download `weights/sft_before/`:
python scripts/download_weights.py --target eval
```

---

## 2. Training (`demo_clean` SFT)

```bash
# 1) Download & extract official RoboTwin 2.0 `demo_clean.zip` archives from `TianxingChen/RoboTwin2.0`:
python scripts/download_robotwin_clean.py --output-root data/RoboTwin2.0_raw --tasks all

# 2) Convert official `demo_clean` HDF5 trajectories (50 tasks x 50 episodes, seen `instructions` + aligned `action`) to LeRobot v2.0:
python scripts/convert_robotwin_clean_to_lerobot.py \
    --raw-root data/RoboTwin2.0_raw \
    --output-root data/RoboTwin_LeRobot \
    --task-config demo_clean \
    --tasks all \
    --max-episodes 50

# 3) Run 8-GPU BF16 SFT from `weights/sft_before/pytorch_model.pt` (batch size 4x8=32, 100k steps; evaluate 90k checkpoint):
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_robotwin_clean.sh
```

---

## 3. Inference & Evaluation (RoboTwin 2.0 + XPolicyLab)

Install the simulator environment following the official [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) guide (`bash scripts/update_xpolicylab.sh`), then install the `Web_VLA` adapter into `RoboTwin/XPolicyLab/policy/Web_VLA`:

```bash
cp -r xpolicylab/policy/Web_VLA /path/to/RoboTwin/XPolicyLab/policy/Web_VLA

# A) Single-task evaluation via XPolicyLab (`unseen` instructions; Clean -> seed 45, Randomized -> seed 44):
cd /path/to/RoboTwin/XPolicyLab/policy/Web_VLA
WEBVLA_TASK_CONFIG=demo_clean WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

WEBVLA_TASK_CONFIG=demo_randomized WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

# B) Full 50-task evaluation via RoboTwin 2.0 official multitask scheduler (`scripts/eval_policy.sh`):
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

## License

Released under the [Apache-2.0 License](LICENSE).
