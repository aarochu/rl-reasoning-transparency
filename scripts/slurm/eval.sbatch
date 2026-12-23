#!/bin/bash
#SBATCH --job-name=rlrt-eval
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval-%j.out

# Arguments go straight to scripts.run_eval:
#   sbatch scripts/slurm/eval.sbatch configs/eval/greedy.yaml --dataset data/processed/smoke.jsonl --name base
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
uv run --frozen --extra gpu python -m scripts.run_eval "$@"
