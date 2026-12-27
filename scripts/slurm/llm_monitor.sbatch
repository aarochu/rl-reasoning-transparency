#!/bin/bash
#SBATCH --job-name=rlrt-monitor
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|adalovelace"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/monitor-%j.out

# The language-model monitor, about 2 GPU-hours for dev and main. Needs a GPU with 40 GB or more
# and about 30 GB of disk for Phi-4, so download it on the login node first. Start with dev:
#   sbatch scripts/slurm/llm_monitor.sbatch dev base sft-own-seed101 grpo-seed100
# Add --explain for the second version. Set HF_HOME first if Phi-4 isn't in the default folder.
# Only go on to main once the wording works on dev and is frozen in the research spec.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python -m scripts.check_gpu
uv run --frozen --extra gpu python -m scripts.llm_monitor ask "$@"
