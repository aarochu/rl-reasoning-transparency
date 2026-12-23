# Running on Amarel

Use the login node for setup only. Generation and training go through Slurm.

Keep NetIDs, account names and private paths out of this repo.

## First visit

See which GPUs exist:

```bash
sinfo -p gpu -N -o "%N %G %t"
```

Check your account and limits:

```bash
sacctmgr show assoc where user=$USER format=Account,Partition,GrpTRES,MaxTRES
```

The [partition guide](https://user-guide-f4258a.gitlab.io/jobs/partitions/) covers the general GPU queue. The roadmap assumes one GPU per user at a time, so confirm that this still holds for your account.

## Environment

Clone the repo, install uv and run this from the repo root:

```bash
uv sync --frozen --extra gpu
```

Download the model once on the login node so that jobs don't have to. Set `HF_HOME` first if your home quota is small.

```bash
uv run --frozen --extra gpu hf download Qwen/Qwen2.5-0.5B-Instruct
```

Create the log folder before the first job. Slurm drops the output if it's missing.

```bash
mkdir -p logs
```

## Jobs

The job files assume the `gpu` partition and the `general` account. Options on the `sbatch` command line override what's in the file.

Start with the GPU check. It should print the GPU name and memory:

```bash
sbatch scripts/slurm/gpu_check.sbatch
```

If PyTorch can't see the GPU, compare the CUDA version it prints with the driver version from `nvidia-smi`. Older GPUs may also be unsupported by recent PyTorch builds. In that case, request a newer one with `--constraint` or `--gres`, or pin an older `torch`.

Build the datasets, then run the baseline smoke test:

```bash
uv run --frozen python -m scripts.build_dataset configs/data/*.yaml
```

```bash
sbatch scripts/slurm/eval.sbatch configs/eval/greedy.yaml --dataset data/processed/smoke.jsonl --name base
```

Check that GRPO can learn 24 problems before starting a full run:

```bash
sbatch scripts/slurm/train.sbatch configs/train/grpo_overfit.yaml
```

```bash
sbatch scripts/slurm/train.sbatch configs/train/grpo.yaml --seed 0
```

The time and memory limits in the job files are guesses until we have real measurements. Every run writes its runtime, GPU-hours and peak memory to `run.json`, so use those to adjust them.
