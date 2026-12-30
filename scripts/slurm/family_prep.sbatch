#!/bin/bash
#SBATCH --job-name=rlrt-family-prep
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/family-prep-%j.out

# First step for a model from another family, about 0.1 GPU-hours. Checks its prompts, runs base on
# `dev`, then records whether training goes ahead and what we predict:
#   sbatch scripts/slurm/family_prep.sbatch llama1b
# Use olmo1b only if Llama can't be used. Commit results/summary/<model>-dev.json before training.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
model=${1:?give a model: llama1b or olmo1b}
[[ $model == llama1b || $model == olmo1b ]] || { echo "unknown model: $model" >&2; exit 1; }
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

folder=${model}_greedy_1024
run scripts.check_prompts "configs/train/grpo_$model.yaml" "configs/eval/$folder.yaml"
[[ -f results/dev/$folder/base/predictions.jsonl ]] || run scripts.run_eval \
    "configs/eval/$folder.yaml" --dataset data/processed/dev.jsonl --name base
run scripts.family_check predict "$model" --out "results/summary/$model-dev.json"
