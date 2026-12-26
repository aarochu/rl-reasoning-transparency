#!/bin/bash
#SBATCH --job-name=rlrt-1.5b
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/1.5b-%A_%a.out

# Repeats the study with Qwen2.5-1.5B-Instruct. About 25 to 35 GPU-hours in all, a guess until the
# first GRPO seed is done. Needs qwen1.5b_prep.sbatch to have passed. Start with one of each arm:
#   sbatch --array=0,1,4 scripts/slurm/qwen1.5b.sbatch
#   sbatch --array=2,3,5,6 scripts/slurm/qwen1.5b.sbatch
# Finished parts are skipped. Don't read any `fresh` results until all seven are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base sft-own-1.5b-seed0 sft-own-1.5b-seed1 sft-own-1.5b-seed2
    grpo-1.5b-seed0 grpo-1.5b-seed1 grpo-1.5b-seed2)
name=${runs[$SLURM_ARRAY_TASK_ID]}
folder=qwen1.5b_greedy_1024
echo "run: $name"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

adapter=()
if [[ $name != base ]]; then
    arm=${name%-seed*}
    seed=${name##*-seed}
    checkpoint=checkpoints/$arm/seed$seed
    # The config files use underscores: sft-own-1.5b is configs/train/sft_own_1.5b.yaml.
    [[ -d $checkpoint/final ]] || run scripts.train "configs/train/${arm//-/_}.yaml" --seed "$seed"
    adapter=(--adapter "$checkpoint/final")
fi
for set in trained_types fresh; do
    [[ -f results/$set/$folder/$name/predictions.jsonl ]] || run scripts.run_eval \
        "configs/eval/$folder.yaml" --dataset "data/processed/$set.jsonl" --name "$name" \
        ${adapter[@]+"${adapter[@]}"}
done
run scripts.pick_option fresh "$name" --first "$folder"
