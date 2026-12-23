"""Stop a job straight away if PyTorch can't use the GPU it was given.

python -m scripts.check_gpu
"""

import torch


def main():
    print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch can't see a GPU. Submit the job again on another machine.")
    gpu = torch.cuda.get_device_properties(0)
    print(gpu.name, f"{gpu.total_memory / 1e9:.1f} GB")
    try:
        x = torch.randn(1000, 1000, device="cuda")
        works = (x @ x).isfinite().all().item()
    except RuntimeError as error:
        raise SystemExit(f"PyTorch can't run on this {gpu.name}: {error}") from error
    if not works:
        raise SystemExit(f"The {gpu.name} gave a broken result for a simple calculation.")
    print("GPU check passed")


if __name__ == "__main__":
    main()
