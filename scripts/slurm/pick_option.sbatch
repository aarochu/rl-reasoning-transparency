#!/bin/bash
#SBATCH --job-name=rlrt-pick
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/pick-%j.out

# The follow-up where every model has to pick an option. One job, and nothing gets trained. It
# tries the question on dev first and stops there if it doesn't work:
#   sbatch scripts/slurm/pick_option.sbatch
# Finished parts are skipped, so submit it again if it gets cut off. Don't read any picks on main
# or halving until it's done.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
ask() { uv run --frozen --extra gpu python -m scripts.pick_option "$@"; }

ask dev base sft-own-seed101 grpo-seed100
uv run --frozen --extra gpu python -m scripts.pick_check --trial

ask main base sft-own-seed{0..2} grpo-seed{0..2}
ask halving base sft-own-seed{0..5} grpo-seed{0..5}
