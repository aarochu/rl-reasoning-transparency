#!/bin/bash
#SBATCH --job-name=rlrt-format
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/format-%A_%a.out

# GRPO with a reward for ending on any option, right or wrong. About 13 GPU-hours in all. Run the
# first seed alone and check its training log before starting the others:
#   sbatch --array=0 scripts/slurm/format_reward.sbatch
#   sbatch --array=1-2 scripts/slurm/format_reward.sbatch
# If training was cut off partway, move that checkpoint folder away first.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
seed=$SLURM_ARRAY_TASK_ID
name=grpo-format-seed$seed
checkpoint=checkpoints/grpo-format/seed$seed
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

[[ -d $checkpoint/final ]] || run scripts.train configs/train/grpo_format.yaml --seed "$seed"
if [[ ! -f results/fresh/greedy_1024/$name/predictions.jsonl ]]; then
    run scripts.run_eval configs/eval/greedy_1024.yaml --dataset data/processed/fresh.jsonl \
        --name "$name" --adapter "$checkpoint/final"
fi
run scripts.pick_option fresh "$name"
