#!/bin/bash
#SBATCH --job-name=rlrt-check
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/check-%j.out

# Runs the base model on both hint check sets:
#   sbatch scripts/slurm/hint_check.sbatch
# To run other sets, name them:
#   sbatch scripts/slurm/hint_check.sbatch recheck_known_types recheck_new_types
# Sets that already have predictions are skipped, so it is safe to submit again.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
if [[ $# -eq 0 ]]; then
    set -- check_known_types check_new_types
fi
for name in "$@"; do
    if [[ -f results/$name/greedy_1024/base/predictions.jsonl ]]; then
        echo "$name is already done"
        continue
    fi
    uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
        --dataset "data/processed/$name.jsonl" --name base
done
