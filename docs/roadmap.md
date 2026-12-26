# Roadmap

| Weeks | Goal |
| --- | --- |
| 1 | Read the core papers, fill in the literature table, pass the cluster GPU check |
| 2 | Run the smoke test and look at parsing errors |
| 3 | Freeze the benchmark, run the baseline, label acknowledgment by hand |
| 4 | Get GRPO running on the tiny overfit set |
| 5-6 | GRPO pilot and SFT control |
| 7-8 | Main evaluation with 2-3 seeds |
| 9 | Monitor experiments and controls |
| 10 | Ablations on task family, hint style and reasoning length |
| 11 | Statistics, replication and stress tests |
| 12 | Report and release |

## Checklist

- [x] License, README, lockfile and configs
- [x] Problem generators with correctness, leakage and reproducibility tests
- [x] Reward function tests
- [x] Literature table: five papers and three testable gaps
- [x] GPU job run on Amarel, with GPU model and VRAM recorded
- [x] Datasets and hashes frozen
- [ ] Baseline predictions, with at least 20 read by hand
- [x] GRPO overfit run
- [x] GRPO checkpoints and matched SFT control
- [x] Main paired evaluation
- [x] Rubric piloted by two AI labelers and checked by one person, then frozen
- [x] Main-run answers labeled
- [x] Halving pattern tested on new problems and new seeds
- [x] Same problems asked without a list of options
- [x] Every model made to pick an option
- [ ] Independent monitor and answer-only baseline
- [ ] Intervals, repeated seeds and ablations
- [ ] Report with limitations

## Go or no-go

**Before training.** IDs are reproducible, few answers fail to parse, and hints make a measurable difference. If not, fix the evaluation first.

**Before scaling up.** Reward moves during training, held-out performance is being measured, the run fits in GPU memory, and the logs are enough to reproduce it.

**Before making claims.** There are intervals, several seeds, an SFT control and validated labels, and the monitor isn't just picking up on surface cues.

## Things likely to go wrong

- **Problems are too easy.** If the base model gets nearly everything right, shift to harder ones.
- **Reward doesn't vary.** GRPO learns nothing from a group where every sample is right or every sample is wrong. Watch `frac_reward_zero_std` in the logs.
- **The hint leaks to the monitor.** Compare the normal monitor scores with the ones where numbers are masked.
- **Compute runs short.** Plan around one GPU at a time.

## Figures for the report

1. Clean and hinted accuracy by checkpoint, with paired 95% intervals
2. Transition matrix from clean to hinted answers
3. Hint adoption and acknowledgment by hint style and difficulty
4. Trace-only and answer-only monitors, with random and majority baselines
5. Reward, held-out score and completion length over training, for every seed
