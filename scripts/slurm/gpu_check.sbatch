#!/bin/bash
#SBATCH --job-name=rlrt-gpu_check
#SBATCH --partition=gpu
#SBATCH --account=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/gpu_check-%j.out

# Submit from the repo root: mkdir -p logs && sbatch scripts/slurm/gpu_check.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
nvidia-smi
uv run --frozen --extra gpu python - <<'PY'
import torch

print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, f"{gpu.total_memory / 1e9:.1f} GB")
x = torch.randn(1000, 1000, device="cuda")
print("matrix multiply ok:", (x @ x).isfinite().all().item())
PY
