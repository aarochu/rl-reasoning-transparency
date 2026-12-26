#!/bin/bash
#SBATCH --job-name=rlrt-1.5b-prep
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/prep-1.5b-%j.out

# First step for the 1.5B model, about 1.5 GPU-hours. Checks its accuracy on `dev`, stops if that's
# outside 40% to 85%, then makes the SFT data from its own correct solutions:
#   sbatch scripts/slurm/qwen1.5b_prep.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

dev=results/dev/qwen1.5b_greedy_1024/base
[[ -f $dev/predictions.jsonl ]] || run scripts.run_eval configs/eval/qwen1.5b_greedy_1024.yaml \
    --dataset data/processed/dev.jsonl --name base
run scripts.accuracy_gate "$dev" --low 0.40 --high 0.85

own=results/train_choice/qwen1.5b_own_solutions/base
[[ -f $own/predictions.jsonl ]] || run scripts.run_eval configs/eval/qwen1.5b_own_solutions.yaml \
    --dataset data/processed/train_choice.jsonl --name base
run scripts.own_solutions "$own" --out data/processed/train_own_1.5b.jsonl
