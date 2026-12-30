#!/bin/bash
#SBATCH --job-name=rlrt-family
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/family-%A_%a.out

# Base and three GRPO seeds for a model from another family, about 14 GPU-hours in all, going by the
# 1.5B Qwen runs. Needs family_prep.sbatch to have passed and its record to be committed. Start with
# base and one seed, then the rest:
#   sbatch --array=0,1 scripts/slurm/family.sbatch llama1b
#   sbatch --array=2,3 scripts/slurm/family.sbatch llama1b
# Finished parts are skipped. Don't read any results until all four are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
model=${1:?give a model: llama1b or olmo1b}
folder=${model}_greedy_1024
grep -q '"go": true' "results/summary/$model-dev.json" ||
    { echo "$model hasn't passed family_prep.sbatch" >&2; exit 1; }
runs=(base "grpo-$model-seed0" "grpo-$model-seed1" "grpo-$model-seed2")
name=${runs[$SLURM_ARRAY_TASK_ID]}
echo "run: $name"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

adapter=()
if [[ $name != base ]]; then
    seed=${name##*-seed}
    checkpoint=checkpoints/grpo-$model/seed$seed
    [[ -d $checkpoint/final ]] || run scripts.train "configs/train/grpo_$model.yaml" --seed "$seed"
    adapter=(--adapter "$checkpoint/final")
fi
for set in trained_types fresh_clean gsm8k_mc; do
    [[ -f results/$set/$folder/$name/predictions.jsonl ]] || run scripts.run_eval \
        "configs/eval/$folder.yaml" --dataset "data/processed/$set.jsonl" --name "$name" \
        ${adapter[@]+"${adapter[@]}"}
    run scripts.pick_option "$set" "$name" --first "$folder"
done
