#!/bin/bash
#SBATCH --job-name=rlrt-halving
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-12
#SBATCH --output=logs/halving-%A_%a.out

# The follow-up on the halving problems. One submission starts thirteen jobs. Jobs 0-6 score the
# seven models from the main runs. Jobs 7-12 train new SFT and GRPO seeds, then score them:
#   sbatch scripts/slurm/halving.sbatch
# To repeat a single job, for example the last one:
#   sbatch --array=12 scripts/slurm/halving.sbatch
# Finished parts are skipped. If training was cut off partway, move that checkpoint folder away
# first. Don't read any `halving` results until all thirteen are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base sft-own-seed{0..2} grpo-seed{0..2} sft-own-seed{3..5} grpo-seed{3..5})
name=${runs[$SLURM_ARRAY_TASK_ID]}
echo "run: $name"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu

adapter=()
if [[ $name != base ]]; then
    arm=${name%-seed*}
    seed=${name##*-seed}
    checkpoint=checkpoints/$arm/seed$seed
    if [[ -d $checkpoint/final ]]; then
        echo "$name is already trained"
    elif ((seed < 3)); then
        # Training it again could give a different model from the one in the main results.
        echo "$checkpoint/final is missing, but it should exist from the main runs" >&2
        exit 1
    else
        uv run --frozen --extra gpu python -m scripts.train "configs/train/${arm//-/_}.yaml" \
            --seed "$seed"
    fi
    adapter=(--adapter "$checkpoint/final")
fi

for set in trained_types halving; do
    if [[ -f results/$set/greedy_1024/$name/predictions.jsonl ]]; then
        echo "$name on $set is already done"
    else
        uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
            --dataset "data/processed/$set.jsonl" --name "$name" ${adapter[@]+"${adapter[@]}"}
    fi
done
