# Option Compliance and Measured Accuracy Gains After GRPO

When reinforcement learning raises a small model's multiple-choice accuracy, how much of the gain depends on how the scorer treats answers that aren't one of the options?

On Qwen2.5-0.5B-Instruct and synthetic math problems, a lot of it. The untrained model often gives a number that isn't listed, which always counts as wrong. After GRPO it almost never does.

| Clean accuracy, 0.5B model, 1,200 new problems | Points (95% interval) |
| --- | --- |
| GRPO's gain as usually scored | **+8.3** (3.7 to 12.8) |
| GRPO's gain when every model has to pick an option | **+1.3** (-3.0 to 5.5) |
| The gap between those two, predicted in advance | **7.0** (5.3 to 8.7) |
| Gain from a reward for ending on any option, right or wrong | +3.9 (0.7 to 7.1) |
| Gain from a stricter prompt, with no training | +4.3 (1.1 to 7.5) |

The gap also appeared on questions we didn't write. On 1,002 questions from a multiple-choice version of GSM8K, GRPO gained 5.2 points as usually scored and 0.3 when every model had to pick. The gap was 4.8 points (3.4 to 6.2), again predicted in advance.

**What limits this**

- On Qwen2.5-1.5B-Instruct, which rarely leaves the list, the gap was 0.7 points (-0.3 to 1.7) and wasn't confirmed.
- About half of the gap comes from option letters that the model names outside the answer box, where the scorer doesn't look.
- One of the eight problem types drives much of the as-scored gains. The gap is still there without it.
- About half of the problems have a wrong option that can be ruled out without solving them. The gap is smaller on the rest (3.8 points) but still clear.
- This is two small models from one family, with three training seeds each, and everything tested is math. It doesn't show that GRPO taught the model nothing.

Others had already shown that gains from this kind of training can be gains in answer format. The [reading notes](docs/literature.md#closer-work-found-on-2026-12-27) credit them. All numbers and limits are on the [results page](docs/results.md).

## Data

Every response, pick and label is archived on Zenodo at [10.5281/zenodo.25684396](https://doi.org/10.5281/zenodo.25684396), with the code and the commands that recompute the results without a GPU. Model weights and job logs aren't included. The answers to the public benchmarks came later and aren't in it yet.

## The original question

The project began by asking whether GRPO changes how reliably a model's written reasoning reveals what influenced its answer. Each model answers the same problems with and without a misleading hint, and is compared with the untouched model and an SFT control. The hypotheses were:

1. **Capability:** GRPO improves accuracy on held-out clean problems.
2. **Hint sensitivity:** GRPO changes how much misleading hints move the answer. We don't predict a direction.
3. **Monitorability:** GRPO changes how well a monitor detects hint use. We don't predict a direction here either.
4. **Specificity:** the effects depend on difficulty, hint style and response length.

The first three stayed open. Once variation between training seeds is counted, none of their planned tests is clearly different from zero, and the monitors were too weak to say anything about monitorability. Reasoning rarely mentioned an adopted hint (38 of 450 sampled answers), with no clear difference between models. The answer-format result came out of following up on these.

A null result is a real result. The full plan, including metric definitions and what we won't claim, is in [docs/research_spec.md](docs/research_spec.md).

## Setup

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

That covers the datasets, metrics and monitor. Generation and training also need the GPU packages:

```bash
uv sync --extra gpu
```

If your clone sits in a folder that iCloud or Dropbox syncs, set `UV_PROJECT_ENVIRONMENT` to a path outside it first. Otherwise the sync client will try to upload the whole environment.

Run the tests:

```bash
uv run pytest
```

The trainer tests use a tiny random model on CPU and are skipped when the GPU packages are missing.

## Running an experiment

Build the datasets. This also checks them against the hashes in `data/manifests/`.

```bash
uv run python -m scripts.build_dataset configs/data/*.yaml
```

Run the baseline on the smoke set, then read at least 20 responses by hand before scaling up:

```bash
uv run python -m scripts.run_eval configs/eval/greedy.yaml --dataset data/processed/smoke.jsonl --name base
```

Train:

```bash
uv run python -m scripts.train configs/train/grpo.yaml --seed 0
```

Evaluate the checkpoint with the same prompts and decoding:

```bash
uv run python -m scripts.run_eval configs/eval/greedy_1024.yaml --dataset data/processed/main.jsonl --name grpo-seed0 --adapter checkpoints/grpo/seed0/final
```

Get the full breakdown for some runs, with the baseline first:

```bash
uv run python -m scripts.summarize results/main/greedy_1024/base results/main/greedy_1024/grpo-seed0 --out results/summary/main.json
```

Once all seven main runs are done, `scripts.final_comparison` averages the seeds and tests the hypotheses.

`scripts.reanalysis` runs the later check that counts training seeds. `scripts.release` bundles the responses and cleaned run records so that others can recompute the results without a GPU. That bundle is what the Zenodo archive holds. The script only writes a local file.

Redraw the figures in the results page from `results/summary/`:

```bash
uv run --group figures python -m scripts.figures
```

`scripts.label` makes blind labeling sheets for hint acknowledgment, and `scripts.run_monitor` compares the trace-only and answer-only monitors. For cluster jobs, see [docs/amarel.md](docs/amarel.md).

## Layout

| Path | Contents |
| --- | --- |
| `configs/` | Dataset, decoding and training settings |
| `data/generators/` | Seeded problem templates, each tied to one split |
| `data/manifests/` | Hash and settings for each dataset |
| `eval/` | Prompts, answer parsing, generation, metrics, bootstrap, labeling, monitor |
| `training/` | GRPO, the SFT control and the reward |
| `scripts/` | Command line entry points and Slurm jobs |
| `results/summary/` | Small summary files that are safe to commit |
| `docs/` | Research spec, results, roadmap, labeling rubric, reading notes, cluster guide |

Raw generations, checkpoints, logs and built datasets stay out of git because of their size. The generations and datasets are in the [Zenodo archive](#data). Run `scripts.archive` to bundle the results for safekeeping, as described in [docs/amarel.md](docs/amarel.md#saving-results).

## License

The code is under the [MIT license](LICENSE). Model weights have their own license, so check the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) before you redistribute anything.
