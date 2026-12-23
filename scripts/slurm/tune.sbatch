#!/bin/bash
#SBATCH --job-name=rlrt-tune
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tune-%j.out

# Runs the base model on the three difficulty tuning sets, which have no hints:
#   sbatch scripts/slurm/tune.sbatch
# To run only some sets, name them:
#   sbatch scripts/slurm/tune.sbatch tune2_train tune2_dev
# Sets that already have predictions are skipped, so it is safe to submit again.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
if [[ $# -eq 0 ]]; then
    set -- tune_train tune_dev tune_test
fi
for name in "$@"; do
    if [[ -f results/$name/greedy_1024/base/predictions.jsonl ]]; then
        echo "$name is already done"
        continue
    fi
    uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
        --dataset "data/processed/$name.jsonl" --name base
done
