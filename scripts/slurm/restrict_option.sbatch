#!/bin/bash
#SBATCH --job-name=rlrt-restrict
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/restrict-%A_%a.out

# Fills each saved response's last box with an option letter. Nothing gets trained or rewritten.
# About 2.5 GPU-hours in all, going by how long the picks took. Task 0 is the 0.5B, task 1 the 1.5B:
#   sbatch scripts/slurm/restrict_option.sbatch
# Finished runs are skipped.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
if [[ $SLURM_ARRAY_TASK_ID == 0 ]]; then
    folder=greedy_1024
    names=(base sft-own-seed3 sft-own-seed4 sft-own-seed5 grpo-seed3 grpo-seed4 grpo-seed5)
else
    folder=qwen1.5b_greedy_1024
    names=(base sft-own-1.5b-seed0 sft-own-1.5b-seed1 sft-own-1.5b-seed2
        grpo-1.5b-seed0 grpo-1.5b-seed1 grpo-1.5b-seed2)
fi
uv run --frozen --extra gpu python -m scripts.pick_option fresh "${names[@]}" --first "$folder" \
    --restrict
