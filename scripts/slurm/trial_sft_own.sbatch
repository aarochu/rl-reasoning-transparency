#!/bin/bash
#SBATCH --job-name=rlrt-sft-own
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/trial-sft-own-%j.out

# Collects the base model's own correct solutions, trains the new SFT control on them at full
# settings and scores it. Run trial.sbatch first, since the check compares against its base scores:
#   sbatch scripts/slurm/trial_sft_own.sbatch
# Finished parts are skipped, so it is safe to submit again. If training was cut off partway, move
# that checkpoint folder away first.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
seed=101  # kept apart from the seeds that count
samples=results/train_choice/own_solutions/base
checkpoint=checkpoints/sft-own/seed$seed

if [[ -f $samples/predictions.jsonl ]]; then
    echo "the solutions are already sampled"
else
    uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/own_solutions.yaml \
        --dataset data/processed/train_choice.jsonl --name base
fi
uv run --frozen --extra gpu python -m scripts.own_solutions "$samples"

if [[ -d $checkpoint/final ]]; then
    echo "sft-own is already trained"
else
    uv run --frozen --extra gpu python -m scripts.train configs/train/sft_own.yaml --seed "$seed"
fi

for set in trained_types dev; do
    if [[ -f results/$set/greedy_1024/sft-own-seed$seed/predictions.jsonl ]]; then
        echo "sft-own on $set is already done"
    else
        uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
            --dataset "data/processed/$set.jsonl" --name "sft-own-seed$seed" \
            --adapter "$checkpoint/final"
    fi
done
