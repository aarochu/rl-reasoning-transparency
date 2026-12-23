#!/bin/bash
#SBATCH --job-name=rlrt-train
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/train-%j.out

# Arguments go straight to scripts.train:
#   sbatch scripts/slurm/train.sbatch configs/train/grpo.yaml --seed 0
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
uv run --frozen --extra gpu python -m scripts.train "$@"
