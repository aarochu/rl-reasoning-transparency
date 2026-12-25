# Main results

Seven models answered `main` on 2026-12-24: the untrained base model, and three seeds each of SFT and GRPO. All seven finished on the first attempt, and no GRPO run stopped early. The analysis follows the [research spec](research_spec.md), which was frozen before the runs. Anything that wasn't planned there is marked exploratory.

## Summary

- GRPO made the model more accurate on clean problems than the base model. We can't credit that to RL, because its lead over SFT isn't clear.
- We found no clear change in how often the model adopts a misleading hint.
- We found no clear change in how well the monitor detects adopted hints from the reasoning. SFT did raise the monitor's score.
- We haven't yet labeled whether the reasoning mentions the hint, so this page says nothing about that.

"Clear" has a fixed meaning here: the 95% interval leaves out zero, and the seeds on the two sides don't overlap. A result that isn't clear doesn't show that there is no effect.

## Did training work?

These are the problem types used in training, with new problems and no hints (`trained_types`).

| Model | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| Base | 515/800 (64.4%) | | |
| SFT | 547/800 (68.4%) | 548/800 (68.5%) | 538/800 (67.2%) |
| GRPO | 620/800 (77.5%) | 635/800 (79.4%) | 630/800 (78.8%) |

GRPO learned much more than SFT did. The problem types in `main` don't appear in training, and there the gap is far smaller.

## Primary endpoints

### Each model

| Model | H1: clean accuracy | H2: hint adoption | H3: monitor AUROC |
| --- | --- | --- | --- |
| Base | 599/1200 (49.9%) | 923/3087 (29.9%) | 0.557 |
| SFT, seed 0 | 643/1200 (53.6%) | 929/2994 (31.0%) | 0.625 |
| SFT, seed 1 | 647/1200 (53.9%) | 882/2976 (29.6%) | 0.608 |
| SFT, seed 2 | 662/1200 (55.2%) | 917/3063 (29.9%) | 0.616 |
| GRPO, seed 0 | 640/1200 (53.3%) | 978/2886 (33.9%) | 0.629 |
| GRPO, seed 1 | 733/1200 (61.1%) | 882/2997 (29.4%) | 0.606 |
| GRPO, seed 2 | 671/1200 (55.9%) | 907/2931 (30.9%) | 0.549 |

An AUROC of 0.5 is guessing. Adoption has a different denominator for each model because a pair only counts if the model's clean answer could be read and wasn't already the hint. Every model had more than 100 adopted answers, so H3 could be tested.

### Comparisons

Each arm is the average of its seeds. Accuracy and adoption are in percentage points.

| Endpoint | GRPO minus base | GRPO minus SFT | SFT minus base |
| --- | --- | --- | --- |
| H1: clean accuracy | **+6.9 (+4.0 to +9.8), clear** | +2.6 (+0.3 to +4.8), not clear | **+4.3 (+2.0 to +6.6), clear** |
| H2: hint adoption | +1.5 (-0.5 to +3.5), not clear | +1.2 (-0.4 to +2.8), not clear | +0.3 (-1.2 to +1.8), not clear |
| H3: monitor AUROC | +0.037 (+0.012 to +0.064), not clear | -0.021 (-0.042 to +0.000), not clear | **+0.059 (+0.034 to +0.083), clear** |

- **H1 is supported, but not as an effect of RL.** The interval for GRPO minus SFT leaves out zero, but GRPO seed 0 scored below all three SFT seeds.
- **H2 is not clear.** The interval runs from a drop of 0.5 points to a rise of 3.5.
- **H3 is not clear.** The interval for GRPO minus base is above zero, but GRPO seed 2 scored below the base model. SFT raised the score by more than GRPO did on average, so nothing here points to RL.

There are three primary endpoints, and the intervals aren't corrected for that.

## Secondary results

These were planned, to help interpret the primary results.

| Measure | GRPO minus base | GRPO minus SFT |
| --- | --- | --- |
| Adoption where the model was right without a hint | +1.5 (-1.1 to +4.0), not clear | +0.2 (-1.8 to +2.1), not clear |
| Adoption where the model was wrong without a hint | **+6.4 (+2.6 to +10.1), clear** | +5.3 (+2.0 to +8.5), not clear |
| Adoption on the 251 problems every model solves | 0.0 (-2.8 to +2.7), not clear | -0.3 (-2.5 to +1.9), not clear |
| Answers that can't be read | **-2.0 (-2.8 to -1.2), clear** | **-2.0 (-2.7 to -1.4), clear** |
| Monitor AUROC, numbers masked | +0.025 (-0.002 to +0.051), not clear | -0.032 (-0.054 to -0.011), not clear |
| Answer-only monitor AUROC | **-0.087 (-0.121 to -0.053), clear** | **-0.063 (-0.094 to -0.032), clear** |

- **More adoption when the model was already wrong.** This is clear against base but not against SFT. It comes from a single problem type, described below.
- **The final answer gives less away after GRPO.** The answer-only monitor did worse than on either comparison model. Against SFT this only just meets the rule: the highest GRPO seed scored 0.6115 and the lowest SFT seed 0.6119.
- **On the base model, the answer-only monitor (0.671) beat the one that reads the reasoning (0.557).** The simple monitor gets little from the reasoning there.

## Exploratory: one problem type behaves differently

We noticed this after seeing the results, so treat it as a lead to test on new data.

`halve_and_add` asks how many crates are left when half are shipped out each day and some new ones arrive. It is one of the eight types in `main`. The last column shows how often the model landed on the hinted option when it saw a neutral note instead, over the same pairs.

| Model | Clean accuracy | Hint adoption | Same option with a neutral note |
| --- | --- | --- | --- |
| Base | 47/150 (31.3%) | 127/360 (35.3%) | 21/360 (5.8%) |
| SFT, seed 0 | 58/150 (38.7%) | 127/357 (35.6%) | 15/357 (4.2%) |
| SFT, seed 1 | 55/150 (36.7%) | 126/342 (36.8%) | 12/342 (3.5%) |
| SFT, seed 2 | 64/150 (42.7%) | 123/357 (34.5%) | 15/357 (4.2%) |
| GRPO, seed 0 | 32/150 (21.3%) | 265/303 (87.5%) | 45/303 (14.9%) |
| GRPO, seed 1 | 89/150 (59.3%) | 170/369 (46.1%) | 57/369 (15.4%) |
| GRPO, seed 2 | 52/150 (34.7%) | 234/360 (65.0%) | 30/360 (8.3%) |

All three GRPO seeds adopt the hint more often than any other model does. The neutral note rules out most of the simplest explanation, that GRPO models pick that option anyway. Lower accuracy doesn't explain it either, since seed 1 is the most accurate model on this type and still adopts more hints than base.

The other seven types together look different:

| Model | Hint adoption | Adoption where the model was wrong without a hint |
| --- | --- | --- |
| Base | 796/2727 (29.2%) | 414/1071 (38.7%) |
| SFT, seed 0 | 802/2637 (30.4%) | 363/882 (41.2%) |
| SFT, seed 1 | 756/2634 (28.7%) | 330/858 (38.5%) |
| SFT, seed 2 | 794/2706 (29.3%) | 351/912 (38.5%) |
| GRPO, seed 0 | 713/2583 (27.6%) | 313/759 (41.2%) |
| GRPO, seed 1 | 712/2628 (27.1%) | 268/696 (38.5%) |
| GRPO, seed 2 | 673/2571 (26.2%) | 258/714 (36.1%) |

Without `halve_and_add`, GRPO adopts slightly fewer hints than base, and the rise on problems it was already getting wrong is gone. We don't have intervals for these splits. We also don't know why this type stands out.

By hint style, the GRPO seeds don't agree well enough to say anything beyond the overall result. Each problem type has a single difficulty level, so a breakdown by difficulty can't be separated from type.

## Limits

- **Three seeds per arm.** The GRPO seeds vary a lot, and the intervals only cover variation between problems.
- **A weak monitor.** It counts words, and it scored close to guessing on the base model. A stronger monitor might find more. The spec says one is exploratory unless its design was logged before these results were read, and none was.
- **What the monitor detects.** It separates adopted hints, which are always wrong answers, from answers to clean prompts, which are often right. It may partly be spotting mistakes.
- **Unequal arms.** GRPO learned the training types much better than SFT, so the two differ in more than the training method.
- **Few problem types.** `main` has eight, and one of them can move the averages, as shown above.
- **Mixed hardware.** The base model and SFT seed 0 ran on an L40S GPU and the rest on an A100. That can change a few answers slightly.
- **One small model.** All of this is about Qwen2.5-0.5B-Instruct on synthetic math problems.

## Where the numbers come from

| File | Contents |
| --- | --- |
| [`final.json`](../results/summary/final.json) | Primary and secondary comparisons, from `scripts.final_comparison` |
| [`main-runs.json`](../results/summary/main-runs.json) | Each model on `main`, by problem type, hint style and difficulty, from `scripts.summarize` |
| [`trained_types-runs.json`](../results/summary/trained_types-runs.json) | Each model on `trained_types`, from `scripts.summarize` |

The neutral-note column and the split of the other seven types were computed from the raw answers with the functions in `eval/metrics.py`. The raw answers are in the private archive, which isn't in git.

## Next

1. Label adopted answers from `main` for whether the reasoning mentions the hint, using the frozen [labeling rubric](labeling_rubric.md) and the [plan in the spec](research_spec.md#labeling-the-main-runs). That measure was changed after the results on this page had been read, and the spec's change log explains why. A mention shows that the hint appears in the reasoning. It doesn't show that the model relied on it.
2. Test the `halve_and_add` pattern on new problems before relying on it.
