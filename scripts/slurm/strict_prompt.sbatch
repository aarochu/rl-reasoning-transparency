#!/bin/bash
#SBATCH --job-name=rlrt-strict
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/strict-%A_%a.out

# Asks the clean `fresh` problems again with stricter instructions. Nothing gets trained. At most
# 2 GPU-hours in all. Build configs/data/fresh_strict.yaml first, then:
#   sbatch scripts/slurm/strict_prompt.sbatch
# Finished parts are skipped. Don't read any `fresh_strict` results until all four are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base grpo-seed3 grpo-seed4 grpo-seed5)
name=${runs[$SLURM_ARRAY_TASK_ID]}
echo "run: $name"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

adapter=()
[[ $name == base ]] || adapter=(--adapter "checkpoints/${name%-seed*}/seed${name##*-seed}/final")
if [[ ! -f results/fresh_strict/greedy_1024/$name/predictions.jsonl ]]; then
    run scripts.run_eval configs/eval/greedy_1024.yaml --dataset data/processed/fresh_strict.jsonl \
        --name "$name" ${adapter[@]+"${adapter[@]}"}
fi
run scripts.pick_option fresh_strict "$name"
