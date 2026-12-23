#!/bin/bash
#SBATCH --job-name=rlrt-screen
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/screen-%j.out

# Runs the base model on all four screening sets, one after another:
#   sbatch scripts/slurm/screen.sbatch
# Sets that already have predictions are skipped, so it is safe to submit again.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
for name in screen_open_before screen_open_after screen_choice_before screen_choice_after; do
    if [[ -f results/$name/greedy/base/predictions.jsonl ]]; then
        echo "$name is already done"
        continue
    fi
    uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy.yaml \
        --dataset "data/processed/$name.jsonl" --name base
done
