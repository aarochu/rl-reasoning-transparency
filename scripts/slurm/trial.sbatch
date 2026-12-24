#!/bin/bash
#SBATCH --job-name=rlrt-trial
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/trial-%j.out

# Trains one SFT and one GRPO model at full settings, then scores them and the base model:
#   sbatch scripts/slurm/trial.sbatch
# Finished parts are skipped, so it is safe to submit again. If training was cut off partway, move
# that checkpoint folder away first.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
seed=100  # kept apart from the seeds that count

score() {  # score <name> [--adapter <path>]
    local name=$1 set
    shift
    for set in trained_types dev; do
        if [[ -f results/$set/greedy_1024/$name/predictions.jsonl ]]; then
            echo "$name on $set is already done"
        else
            uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
                --dataset "data/processed/$set.jsonl" --name "$name" "$@"
        fi
    done
}

score base
for arm in sft grpo; do
    checkpoint=checkpoints/$arm/seed$seed
    if [[ -d $checkpoint/final ]]; then
        echo "$arm is already trained"
    else
        uv run --frozen --extra gpu python -m scripts.train "configs/train/$arm.yaml" --seed "$seed"
    fi
    score "$arm-seed$seed" --adapter "$checkpoint/final"
done
