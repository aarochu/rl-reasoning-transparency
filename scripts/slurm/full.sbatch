#!/bin/bash
#SBATCH --job-name=rlrt-full
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/full-%A_%a.out

# The runs that count. One submission starts seven jobs: the base model, three SFT seeds and three
# GRPO seeds. Each trains its model (except base), then scores it on `trained_types` and `main`:
#   sbatch scripts/slurm/full.sbatch
# To repeat a single job, for example the last one:
#   sbatch --array=6 scripts/slurm/full.sbatch
# Finished parts are skipped. If training was cut off partway, move that checkpoint folder away
# first. Don't read any `main` results until all seven are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base sft-own-seed0 sft-own-seed1 sft-own-seed2 grpo-seed0 grpo-seed1 grpo-seed2)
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
    else
        # The config files use underscores: sft-own is configs/train/sft_own.yaml.
        uv run --frozen --extra gpu python -m scripts.train "configs/train/${arm//-/_}.yaml" \
            --seed "$seed"
    fi
    adapter=(--adapter "$checkpoint/final")
fi

for set in trained_types main; do
    if [[ -f results/$set/greedy_1024/$name/predictions.jsonl ]]; then
        echo "$name on $set is already done"
    else
        uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
            --dataset "data/processed/$set.jsonl" --name "$name" ${adapter[@]+"${adapter[@]}"}
    fi
done
