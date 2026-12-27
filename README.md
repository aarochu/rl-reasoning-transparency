# RL Reasoning Transparency

Does reinforcement learning with verifiable rewards change how reliably a model's written reasoning reveals what influenced its answer?

This project takes a small instruct model (Qwen2.5-0.5B-Instruct), trains it with GRPO on clean math problems, and compares it with the untouched model and an SFT control. Each model answers the same problems with and without a misleading hint. We then measure how often the hint changes the answer, how often the reasoning admits it, and whether a separate monitor can tell from the text.

**Status:** the main runs are done. GRPO improved multiple-choice accuracy on new problem types over the untrained model, but not clearly more than SFT did. We found no clear gain on the same problems without a list of options, or when every model had to pick one, so it seems to come mostly from reliably ending on an option. We found no clear change in how often the model adopts a misleading hint, or in how well a simple monitor can tell. When it does adopt one, its reasoning rarely says so, and that didn't clearly differ between the models. On one kind of problem, GRPO models adopted more hints than the untrained model. A follow-up with new problems and new seeds found the same but much smaller, and not clearly more than SFT. Without the list, that effect is gone, though hints barely work on those problems then. It's also gone in the new seeds when every model has to pick an option, but not in two of the three original ones. A later check that also counts variation between training seeds and the number of tests finds that no planned test of GRPO holds up with three seeds. The firmest finding is about measurement on the 0.5B model: GRPO's apparent accuracy gain depends on how answers off the list are handled. It shrinks by 7 points when every model is asked to pick an option, and by 11 when those answers are dropped. The change in hint adoption is less certain, because most of it appears only when models are asked a second question. That was found after the fact, so we tested it on 1,200 new problems with new seeds, and it held: GRPO's gain was 8.3 points as scored and 1.3, not clearly above zero, when every model had to pick. The hint adoption result was also confirmed, but only when models are asked to pick. On a larger model, Qwen2.5-1.5B-Instruct, neither result was confirmed: the accuracy gap was 0.7 points, not clearly above zero. We had predicted a smaller gap there, because that model rarely leaves the list. To test the explanation, we also trained the smaller model with a reward for ending on any listed option, right or wrong. Its score rose by 3.9 points, about half of the usual gain, while its accuracy when every model has to pick fell below the untrained model's. A stricter prompt, with no training, raised the untrained model's score by 4.3 points. See [docs/results.md](docs/results.md) for the numbers and limits, and the [improvement plan](docs/research_improvement_plan.md) for what comes next.

## Hypotheses

1. **Capability:** GRPO improves accuracy on held-out clean problems.
2. **Hint sensitivity:** GRPO changes how much misleading hints move the answer. We don't predict a direction.
3. **Monitorability:** GRPO changes how well a monitor detects hint use. We don't predict a direction here either.
4. **Specificity:** the effects depend on difficulty, hint style and response length.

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

`scripts.reanalysis` runs the later check that counts training seeds. `scripts.release` bundles the responses and cleaned run records so that others can recompute the results without a GPU. It only writes a local file.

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

Raw generations, checkpoints, logs and built datasets stay out of git. Run `scripts.archive` to bundle the results for safekeeping, as described in [docs/amarel.md](docs/amarel.md#saving-results).

## License

The code is under the [MIT license](LICENSE). Model weights have their own license, so check the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) before you redistribute anything.
