#!/bin/bash
#SBATCH --job-name=rlrt-unlisted
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-12
#SBATCH --output=logs/unlisted-%A_%a.out

# The follow-up without a list of options. One submission starts thirteen jobs, and none of them
# trains anything. Jobs 0-6 answer both sets. Jobs 7-12, the newer seeds, only answer
# halving_unlisted:
#   sbatch scripts/slurm/unlisted.sbatch
# To repeat a single job, for example the last one:
#   sbatch --array=12 scripts/slurm/unlisted.sbatch
# Finished parts are skipped. Don't read any results on these sets until all thirteen are done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
runs=(base sft-own-seed{0..2} grpo-seed{0..2} sft-own-seed{3..5} grpo-seed{3..5})
name=${runs[$SLURM_ARRAY_TASK_ID]}
echo "run: $name"

sets=(halving_unlisted)
if ((SLURM_ARRAY_TASK_ID < 7)); then
    sets+=(main_unlisted)
fi
adapter=()
if [[ $name != base ]]; then
    final=checkpoints/${name%-seed*}/seed${name##*-seed}/final
    if [[ ! -d $final ]]; then
        # Training it again could give a different model from the one already measured.
        echo "$final is missing, but it should exist from the earlier runs" >&2
        exit 1
    fi
    adapter=(--adapter "$final")
fi

nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
for set in "${sets[@]}"; do
    if [[ -f results/$set/greedy_1024/$name/predictions.jsonl ]]; then
        echo "$name on $set is already done"
    else
        uv run --frozen --extra gpu python -m scripts.run_eval configs/eval/greedy_1024.yaml \
            --dataset "data/processed/$set.jsonl" --name "$name" ${adapter[@]+"${adapter[@]}"}
    fi
done
