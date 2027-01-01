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

The `gpu` partition also has a few older Volta machines that our PyTorch version can't use. Every job file asks for `ampere` or `adalovelace` instead, and runs `scripts.check_gpu` first, so a job on the wrong machine stops with a clear message. To see what each machine has:

```bash
sinfo -p gpu -N -o "%N %f"
```

If every job fails within seconds with an `uncorrectable ECC error`, a GPU on that machine is broken. `sacct` shows which machine it was. Submit again with `--exclude=<machine>`.

Don't change the PyTorch version to fit an older GPU. That could make new runs differ slightly from earlier ones.

A crashed job disappears from `squeue` just like a finished one. To see how it ended:

```bash
sacct -u $USER -S today -X --format=JobID,JobName%12,State%20,ExitCode,Elapsed,NodeList
```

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

When it finishes, this shows how the reward changed and whether it rose enough:

```bash
uv run --frozen python -m scripts.training_log checkpoints/grpo-overfit/seed0
```

Next comes the trial, which trains one SFT and one GRPO model at full settings and scores both, along with the base model:

```bash
sbatch scripts/slurm/trial.sbatch
```

If the job stops early, submit it again and it will skip the finished parts. If it was cut off during training, move that checkpoint folder away first. When it's done, this gives the verdict:

```bash
uv run --frozen python -m scripts.trial_check --out results/summary/trial.json
```

The first trial failed because of the SFT control, so there is a second one for its replacement. This job samples the base model's own solutions, trains on the correct ones and scores the result:

```bash
sbatch scripts/slurm/trial_sft_own.sbatch
```

It can also be submitted again if it stops early, in the same way as the first one. This gives the verdict:

```bash
uv run --frozen python -m scripts.trial_check --arms sft-own --seed 101 --out results/summary/trial-sft-own.json
```

The job also writes `data/manifests/train_own.json`. Other datasets can be rebuilt from their settings, but this one depends on sampled responses, so commit its manifest and keep the archive that holds the samples.

Only start the main runs once the trial passes and the research spec is frozen. One command starts all seven jobs: the base model, three SFT seeds and three GRPO seeds.

```bash
sbatch scripts/slurm/full.sbatch
```

If one of them fails, repeat only that one. The number is at the end of its log file's name, so this repeats job 6:

```bash
sbatch --array=6 scripts/slurm/full.sbatch
```

As before, finished parts are skipped, and a checkpoint folder from a training run that was cut off has to be moved away first.

Don't read any results on `main` until all seven are done. Then this compares them:

```bash
uv run --frozen python -m scripts.final_comparison --out results/summary/final.json
```

### The halving follow-up

This tests a pattern from the main results on new problems and new training seeds. The [plan is in the spec](research_spec.md#follow-up-the-halving-problems). Build the problems on the cluster first. If the hash doesn't match the frozen one, the command stops.

```bash
uv run --frozen python -m scripts.build_dataset configs/data/halving.yaml
```

Then start all thirteen jobs. Seven only score models from the main runs, and six train a new model first.

```bash
sbatch scripts/slurm/halving.sbatch
```

Repeat a failed job as above, with its number: `sbatch --array=12 scripts/slurm/halving.sbatch`. Don't read any `halving` results until all thirteen are done. Then run the analysis:

```bash
uv run --frozen python -m scripts.halving_check --out results/summary/halving.json
```

An unplanned check looks at answers that aren't one of the four options, on both `main` and `halving`. It needs the runs from both:

```bash
uv run --frozen python -m scripts.option_check --out results/summary/option_check.json
```

### The follow-up without a list

This asks the `main` and `halving` problems again without listing options. The [plan is in the spec](research_spec.md#follow-up-no-list-of-options). It needs the checkpoints and results from both earlier rounds, and trains nothing. Build the prompts on the cluster first:

```bash
uv run --frozen python -m scripts.build_dataset configs/data/main_unlisted.yaml configs/data/halving_unlisted.yaml
```

Then start all thirteen jobs:

```bash
sbatch scripts/slurm/unlisted.sbatch
```

Don't read any results on these two sets until all thirteen are done. Then run the analysis:

```bash
uv run --frozen python -m scripts.unlisted_check --out results/summary/unlisted.json
```

### The follow-up where every model has to pick

This asks each model which option it chooses, after the answers it already gave on `main` and `halving`. The [plan is in the spec](research_spec.md#follow-up-every-model-has-to-pick-an-option). It needs the checkpoints and answers from the earlier rounds, including the trial runs on `dev`, and trains nothing. It's a single job:

```bash
sbatch scripts/slurm/pick_option.sbatch
```

The job tries the question on `dev` first. If the picks don't match the answers the models already gave there, it stops before `main` and `halving`, and the log says which model failed. The spec says what to do then.

Finished parts are skipped, so if the job runs out of time, submit it again. Don't read any picks on `main` or `halving` until the whole job is done. Then run the analysis:

```bash
uv run --frozen python -m scripts.pick_check --out results/summary/pick.json
```

### Confirming the answer-format results

The `fresh` job took 6.0 GPU-hours, the 1.5B jobs 19.5 and the format-only reward 13. The language-model monitor's two runs on `dev` took 0.5. It failed there, so don't run it on anything else. The [plan is in the spec](research_spec.md#confirming-the-answer-format-results), and the [improvement plan](research_improvement_plan.md) has the order and the costs. Build the new problems first:

```bash
uv run --frozen python -m scripts.build_dataset configs/data/fresh.yaml
```

This scores and asks for picks from seven models that already exist, for about 6 GPU-hours:

```bash
sbatch scripts/slurm/fresh.sbatch
```

Don't read any `fresh` results until all seven are done. Then run the test:

```bash
uv run --frozen python -m scripts.format_check fresh --out results/summary/fresh.json
```

The other jobs are `strict_prompt.sbatch`, `llm_monitor.sbatch`, `qwen1.5b_prep.sbatch` followed by `qwen1.5b.sbatch`, and `format_reward.sbatch`. Each says at the top how to start it, what it costs and what to check first.

### Public benchmarks

This scores 11 models that already exist on two public sets. The [plan is in the spec](research_spec.md#follow-up-public-benchmarks), and nothing gets trained. Build the sets on the login node first. Reading MMLU needs the `gpu` extra. If a hash doesn't match the frozen one, the command stops.

```bash
uv run --frozen --extra gpu python -m scripts.build_benchmark configs/benchmarks/*.yaml
```

Then start all 11 jobs. They took 2.6 GPU-hours:

```bash
sbatch scripts/slurm/benchmarks.sbatch
```

Don't read any results on these sets until all 11 are done. Then run the analysis:

```bash
uv run --frozen python -m scripts.benchmark_check --out results/summary/benchmarks.json
```

### A second model family

This repeats the scoring test on Llama-3.2-1B-Instruct. The [plan is in the spec](research_spec.md#follow-up-a-second-model-family). First ask for access on the [model's page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) and accept its license. Once access is granted, log in on the login node with a read token:

```bash
uv run --frozen --extra gpu hf auth login
```

Then download the version we use:

```bash
uv run --frozen --extra gpu hf download meta-llama/Llama-3.2-1B-Instruct --revision 9213176726f574b556790deb65791e0c5aa438b6 --exclude "original/*"
```

Build the clean version of `fresh`:

```bash
uv run --frozen python -m scripts.build_dataset configs/data/fresh_clean.yaml
```

The first job checks the prompts and runs base on `dev`, for about 0.1 GPU-hours. It fails on purpose if the model finds the problems too easy or too hard:

```bash
sbatch scripts/slurm/family_prep.sbatch llama1b
```

Commit `results/summary/llama1b-dev.json`, which holds the prediction, before training anything. Then start base and one seed:

```bash
sbatch --array=0,1 scripts/slurm/family.sbatch llama1b
```

If both work, start the other two seeds. All four together should take about 14 GPU-hours, going by the 1.5B Qwen runs:

```bash
sbatch --array=2,3 scripts/slurm/family.sbatch llama1b
```

Don't read any results until all four are done. Then run the analysis:

```bash
uv run --frozen python -m scripts.family_check test llama1b --out results/summary/llama1b.json
```

If access is refused or the first job says stop, the plan allows one try with `olmo1b` instead. Llama did stop, and OLMo passed. OLMo is slower, so give its training jobs more time, because a job that runs out of time has to train again from the start:

```bash
sbatch --time=24:00:00 --array=0,1 scripts/slurm/family.sbatch olmo1b
```

## Limits and updates

The time and memory limits in the job files are guesses until we have real measurements. Every run writes its runtime, GPU-hours and peak memory to `run.json`, so use those to adjust them.

Don't run `git pull` while a job is waiting or running. Jobs read the code from this folder, so they would pick up the change partway through.

## Saving results

Full responses are only on the cluster until you copy them, because git ignores them. After each batch of runs, bundle everything into one file:

```bash
uv run --frozen python -m scripts.archive
```

This writes `archive/runs-<time>.tar.gz` and prints its hash. It also updates `results/summary/run_index.json`, which lists every run with its settings, code version and hashes.

Then, from the repo folder on your own computer, copy the archives over:

```bash
mkdir -p archive && scp "<netid>@amarel.rutgers.edu:rl-reasoning-transparency/archive/*.tar.gz" archive/
```

The archive holds the job logs, which can name machines and accounts, so don't publish it as it is. Checkpoints aren't included, and [run_history.md](run_history.md) has the code versions for the early runs that didn't record them. Copy any that the paper depends on separately.
