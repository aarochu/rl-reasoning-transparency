#!/bin/bash
#SBATCH --job-name=rlrt-fresh
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/fresh-%A_%a.out

# Confirms the answer-format results on new problems. Nothing gets trained. About 6 GPU-hours:
#   sbatch scripts/slurm/fresh.sbatch
# Finished parts are skipped. Don't read any `fresh` results until all seven are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base sft-own-seed3 sft-own-seed4 sft-own-seed5 grpo-seed3 grpo-seed4 grpo-seed5)
name=${runs[$SLURM_ARRAY_TASK_ID]}
echo "run: $name"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

adapter=()
[[ $name == base ]] || adapter=(--adapter "checkpoints/${name%-seed*}/seed${name##*-seed}/final")
if [[ ! -f results/fresh/greedy_1024/$name/predictions.jsonl ]]; then
    run scripts.run_eval configs/eval/greedy_1024.yaml --dataset data/processed/fresh.jsonl \
        --name "$name" ${adapter[@]+"${adapter[@]}"}
fi
run scripts.pick_option fresh "$name"
