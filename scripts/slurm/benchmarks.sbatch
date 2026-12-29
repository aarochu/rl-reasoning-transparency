#!/bin/bash
#SBATCH --job-name=rlrt-bench
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-10
#SBATCH --output=logs/bench-%A_%a.out

# Scores 11 models that already exist on two public benchmarks. Nothing gets trained. About 3
# GPU-hours in all, which is a guess. Build both datasets first (see docs/amarel.md), then:
#   sbatch scripts/slurm/benchmarks.sbatch
# Finished parts are skipped. Don't read any results on these sets until all 11 are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
small=(base grpo-seed3 grpo-seed4 grpo-seed5
    grpo-format-seed0 grpo-format-seed1 grpo-format-seed2)
large=(base grpo-1.5b-seed0 grpo-1.5b-seed1 grpo-1.5b-seed2)
i=$SLURM_ARRAY_TASK_ID
if ((i < ${#small[@]})); then
    name=${small[i]}
    folder=greedy_1024
else
    name=${large[i - ${#small[@]}]}
    folder=qwen1.5b_greedy_1024
fi
echo "run: $name in $folder"

adapter=()
if [[ $name != base ]]; then
    checkpoint=checkpoints/${name%-seed*}/seed${name##*-seed}/final
    [[ -d $checkpoint ]] || { echo "$checkpoint is missing, and this job doesn't train" >&2; exit 1; }
    adapter=(--adapter "$checkpoint")
fi
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
run() { uv run --frozen --extra gpu python -m "$@"; }

for set in gsm8k_mc mmlu_math; do
    if [[ ! -f results/$set/$folder/$name/predictions.jsonl ]]; then
        run scripts.run_eval "configs/eval/$folder.yaml" --dataset "data/processed/$set.jsonl" \
            --name "$name" ${adapter[@]+"${adapter[@]}"}
    fi
    run scripts.pick_option "$set" "$name" --first "$folder"
done
