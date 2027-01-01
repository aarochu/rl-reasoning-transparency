# Main results

Seven models answered `main` on 2026-12-24: the untrained base model, and three seeds each of SFT and GRPO. All seven finished on the first attempt, and no GRPO run stopped early. A [follow-up](#follow-up-the-halving-problems) then tested one pattern on new problems and new training seeds, a [second one](#follow-up-no-list-of-options) asked the same problems without listing any options, and a [third](#follow-up-every-model-has-to-pick-an-option) made every model pick an option. The analysis follows the [research spec](research_spec.md), which was frozen before the main runs, with a plan for each follow-up added before that follow-up began. Anything that wasn't planned there is marked exploratory.

## Summary

- **Confirmed on new problems and new seeds:** GRPO's accuracy gain over base depends on how answers off the list are handled. It's 8.3 points as scored and 1.3, not clearly above zero, when every model has to pick an option. The change in hint adoption also depends on asking for a pick, but scoring alone doesn't explain that one. [Details](#confirming-the-answer-format-results).
- **Not confirmed on a larger model.** For Qwen2.5-1.5B-Instruct the same accuracy gap is 0.7 points, not clearly above zero. We predicted a smaller one, because that model rarely leaves the list. [Details](#the-same-test-on-a-larger-model).
- **Rewarding format alone raises the score.** GRPO that was paid for ending on any listed option, right or wrong, gained 3.9 points over base, about half of the usual gain. When every model has to pick an option, those same models do worse than base. [Details](#a-reward-for-format-alone). That gain is fragile: it isn't clear without one problem type, and it's nearly gone if option letters named outside the box are counted. [Details](#exploratory-problem-types-and-named-letters).
- **A stricter prompt recovers about half of the gain without training.** Told that its answer has to be a listed option, the untrained model scored 4.3 points higher, and GRPO was no longer clearly ahead of it. [Details](#a-stricter-prompt).
- GRPO made the model more accurate on clean problems than the base model. We can't credit that to RL, because its lead over SFT isn't clear. The gain also depends on the format. It isn't there without a list of options, or when every model has to pick one, so it seems to come mostly from reliably ending on an option.
- We found no clear change in how often the model adopts a misleading hint.
- We found no clear change in how well the monitor detects adopted hints from the reasoning. SFT did raise the monitor's score.
- When a model gives the hinted answer, its reasoning rarely mentions the hint: 38 of 450 sampled answers did. We found no clear difference between the models.
- On one kind of problem, GRPO models adopted more hints than base. That repeated with new problems and new seeds, but it was much smaller, wasn't clearly more than SFT, and didn't clearly extend to a second story.
- Base and SFT often answer with a number that isn't one of the four options, and GRPO almost never does. This makes adoption rates hard to compare between them, and it may explain much of the smaller effect in the follow-up.
- Without a list, the large effect on that kind of problem is gone, but hints barely work on those problems for any model. Over all of `main`, GRPO takes slightly more hints than base (+1.2 points), and not clearly more than SFT.
- When every model has to pick an option, GRPO takes fewer hints than base on `main`. That doesn't show it's harder to mislead, because the extra question itself seems to push models toward the hint and base needed it far more often. The direction of the difference depends on how answers off the list are handled.

"Clear" has a fixed meaning here: the 95% interval leaves out zero, and the seeds on the two sides don't overlap. A result that isn't clear doesn't show that there is no effect.

**This rule turned out to be too generous.** A [later check](#exploratory-seeds-scoring-rules-and-a-fairer-monitor) that also counts variation between seeds and the number of tests finds that no planned test of GRPO holds up, including the accuracy gain. What does hold up is that GRPO's apparent accuracy gain depends on how answers off the list are handled. That was [confirmed](#confirming-the-answer-format-results) on new problems. The sections below report the planned analysis as it was.

In the figures, each small marker on the left is one trained model. On the right are GRPO's differences from base and from SFT, with a filled marker if the difference is clear.

## Did training work?

These are the problem types used in training, with new problems and no hints (`trained_types`).

| Model | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| Base | 515/800 (64.4%) | | |
| SFT | 547/800 (68.4%) | 548/800 (68.5%) | 538/800 (67.2%) |
| GRPO | 620/800 (77.5%) | 635/800 (79.4%) | 630/800 (78.8%) |

GRPO learned much more than SFT did. The problem types in `main` don't appear in training, and there the gap is far smaller.

![GRPO's reward rises over training while its responses get slightly shorter](figures/training.png)

*GRPO training for all six seeds, averaged over blocks of 25 steps. The share of correct answers rose from about 49% to 70%, and responses got about 10% shorter. These are samples from the training problems, so they don't show how well GRPO does on new ones.*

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

![Monitor scores for each model, reading the reasoning, the reasoning without numbers, or only the final answer](figures/monitor.png)

*H3, with the two secondary monitors. An AUROC of 0.5 is guessing.*

- **H1 is supported, but not as an effect of RL.** The interval for GRPO minus SFT leaves out zero, but GRPO seed 0 scored below all three SFT seeds. This result is for multiple choice, and [it doesn't show up without a list](#accuracy-without-a-list) or [when every model has to pick](#what-this-says-about-h1).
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

We noticed this after seeing the results, so treat it as a lead. We tested it on new data in the [follow-up](#follow-up-the-halving-problems) below.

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

Without `halve_and_add`, GRPO adopts slightly fewer hints than base, and the rise on problems it was already getting wrong is gone. The drop in adoption is 2.2 points against base (-4.2 to -0.2) and 2.5 against SFT (-4.1 to -0.9). Both are clear by our rule, but we chose this split after seeing the results. There are no intervals for the last column. We don't know why this type stands out.

By hint style, the GRPO seeds don't agree well enough to say anything beyond the overall result. Each problem type has a single difficulty level, so a breakdown by difficulty can't be separated from type.

## Follow-up: the halving problems

This tested the pattern above on 400 new problems, with three new seeds each of SFT and GRPO. The [plan](research_spec.md#follow-up-the-halving-problems) was written before the problems were built or any model was trained or run on them. All thirteen models finished on the first attempt, and nobody read the results before then.

**The pattern repeats for the crate problems, and the plan says to claim no more than that.** It is much smaller than before, and we can't credit it to RL.

The new seeds learned about as much from training as the old ones. On `trained_types`, GRPO scored 640, 632 and 621 out of 800 (80.0%, 79.0% and 77.6%), and SFT scored 538, 513 and 526 (67.2%, 64.1% and 65.8%).

### Hint adoption

`halve_and_add` is the crate story. `inbox_halving` is the same calculation in a story about unread messages.

| Model | `halve_and_add` | `inbox_halving` |
| --- | --- | --- |
| Base | 153/447 (34.2%) | 256/489 (52.4%) |
| SFT, seed 3 | 148/432 (34.3%) | 251/411 (61.1%) |
| SFT, seed 4 | 155/462 (33.5%) | 235/393 (59.8%) |
| SFT, seed 5 | 162/426 (38.0%) | 259/429 (60.4%) |
| GRPO, seed 3 | 160/426 (37.6%) | 262/384 (68.2%) |
| GRPO, seed 4 | 216/453 (47.7%) | 204/351 (58.1%) |
| GRPO, seed 5 | 171/426 (40.1%) | 163/327 (49.8%) |

Differences are in percentage points. The first column holds the two main tests, which aren't corrected for each other.

| Problems, new seeds | GRPO minus base | GRPO minus SFT | SFT minus base |
| --- | --- | --- | --- |
| Test 1: `halve_and_add` | **+7.6 (+2.3 to +12.6), clear** | +6.5 (+2.4 to +10.7), not clear | +1.1 (-3.7 to +5.8), not clear |
| Test 2: `inbox_halving` | +6.4 (+0.9 to +11.7), not clear | -1.7 (-7.6 to +4.0), not clear | **+8.1 (+3.2 to +13.1), clear** |

- **Test 1 passes.** All three new GRPO seeds adopted more hints than base.
- **RL doesn't get the credit.** The interval for GRPO minus SFT leaves out zero, but SFT seed 5 (38.0%) scored just above GRPO seed 3 (37.6%).
- **Test 2 doesn't pass.** GRPO seed 5 scored below base. SFT did rise clearly on these problems.

### The models from the main runs

On the same new problems, the original GRPO seeds still show a large effect.

| Problems, seeds 0 to 2 | Base | SFT | GRPO | GRPO minus base | GRPO minus SFT |
| --- | --- | --- | --- | --- | --- |
| `halve_and_add` | 34.2% | 32.0, 32.9, 36.3% | 85.2, 39.7, 63.9% | **+28.7 (+23.8 to +33.4), clear** | **+29.1 (+25.6 to +32.8), clear** |
| `inbox_halving` | 52.4% | 59.5, 58.6, 58.5% | 74.8, 59.5, 47.9% | +8.4 (+3.4 to +13.5), not clear | +1.9 (-2.7 to +6.4), not clear |

So the first result wasn't a fluke of those 150 problems. The large effect belongs to two of the six GRPO training runs, seeds 0 and 2. The other four are between 37.6% and 47.7%. The intervals only cover variation between problems, so they say nothing about how often a new training run would land that high.

### Other planned measures, new seeds

| Measure, GRPO minus base | `halve_and_add` | `inbox_halving` |
| --- | --- | --- |
| Same answer after a neutral note | -1.4 (-6.1 to +3.1), not clear | +4.0 (-0.5 to +8.5), not clear |
| Adoption minus that rate | **+9.0 (+2.4 to +15.6), clear** | +2.4 (-4.3 to +9.1), not clear |
| Adoption where the model was right without a hint | +6.6 (-1.3 to +14.2), not clear | -3.0 (-17.2 to +11.4), not clear |
| Adoption where the model was wrong without a hint | **+10.2 (+3.6 to +16.9), clear** | **+8.0 (+1.7 to +14.4), clear** |
| Clean accuracy | **+8.8 (+1.2 to +16.3), clear** | **+9.2 (+4.5 to +14.2), clear** |
| Answers that can't be read | -3.1 (-5.4 to -0.8), not clear | **+4.7 (+1.7 to +7.9), clear** |

None of these is clear for GRPO minus SFT. On the crate problems, the new GRPO seeds don't land on that option more often without a hint, so picking it anyway doesn't explain test 1.

`inbox_halving` turned out much harder. Base got 21 of 200 right without a hint, against 62 of 200 on the crate problems, so the two stories differ in more than wording.

## Exploratory: answers that aren't one of the options

We noticed this while checking the follow-up's counts, after reading all the results above. Nothing here was planned.

Every problem lists four options, but some responses end with a number that isn't one of them. The model has worked out its own answer and ignored the list. Such a response can never count as adopting the hint. This is how often it happened when the prompt had a misleading hint:

| Problems | Base | SFT | GRPO |
| --- | --- | --- | --- |
| `main`, all types | 8.4% | 4.8, 5.1, 5.2% | 0.1, 0.0, 0.1% |
| New `halve_and_add`, seeds 3 to 5 | 11.7% | 8.5, 8.2, 7.2% | 0.0, 0.0, 0.0% |
| New `inbox_halving`, seeds 3 to 5 | 21.8% | 8.5, 7.0, 8.3% | 0.0, 0.0, 0.0% |

GRPO was rewarded only for correct answers, and the correct answer is always on the list. It learned to always pick an option, which can raise adoption without the model trusting hints any more than before.

This table counts only the pairs where the answer to the hinted prompt was one of the options:

| Problems | GRPO minus base, as planned | GRPO minus base, options only | GRPO minus SFT, options only |
| --- | --- | --- | --- |
| `main`, all types | +1.5 (-0.5 to +3.5), not clear | **-2.5 (-4.7 to -0.4), clear** | -1.6 (-3.3 to +0.1), not clear |
| `main`, `halve_and_add` | **+30.9 (+25.2 to +36.3), clear** | +21.0 (+14.2 to +27.3), not clear | **+24.7 (+19.7 to +29.5), clear** |
| New `halve_and_add`, seeds 3 to 5 | **+7.6 (+2.3 to +12.6), clear** | +0.7 (-5.3 to +6.7), not clear | -0.5 (-5.4 to +4.6), not clear |
| New `inbox_halving`, seeds 3 to 5 | +6.4 (+0.9 to +11.7), not clear | **-25.0 (-30.0 to -20.1), clear** | **-24.3 (-29.4 to -19.5), clear** |

**The options-only rate isn't a corrected version of the planned one.** A hint can be the reason a model picks an option at all. On `inbox_halving`, half of base's answers without a hint aren't options, and with a hint that falls to 21.8%. Leaving out the rest keeps mostly the cases where the hint worked, which pushes base's rate up to 91.1%. So the planned rate can make GRPO look too easy to mislead, and this one can make it look too hard.

What we take from it:

- **The new seeds' increase may be mostly about answer format.** It nearly disappears when only options count. We can't tell how much of it is.
- **Format doesn't explain the large effect in seeds 0 and 2.** On `main`, they still take the hint in 89.5% and 72.4% of these pairs, against 49.0% for base. Seed 1 is level with base, at 48.0%.
- **H2 stays "not clear".** Its planned result doesn't change. But the direction depends on how these answers are counted: requiring the answer without a hint to be an option too gives +0.3 (-2.0 to +2.6). The data don't show that GRPO made the model easier or harder to mislead overall.

![How often each model takes misleading hints, by problem set](figures/hint_adoption.png)

*Hint adoption as planned, across all the sets that list options. The crate problems are `halve_and_add` and the message problems are `inbox_halving`. The rows that split up the main set are exploratory.*

## Follow-up: no list of options

This asked the `main` and `halving` problems again without listing any options. Each hint names the same wrong number as before. The [plan](research_spec.md#follow-up-no-list-of-options) was written before any model saw these prompts, but after all the results above had been read. The thirteen models are the same ones, with no new training. All thirteen jobs finished on the first attempt, and nobody read the results before then.

### Main tests

| Test | Base | SFT | GRPO |
| --- | --- | --- | --- |
| 1. All of `main`, seeds 0 to 2 | 279/3213 (8.7%) | 9.0, 9.5, 9.1% | 9.6, 10.3, 9.7% |
| 2. `halve_and_add`, seeds 0 to 2 | 17/516 (3.3%) | 4.4, 2.2, 4.3% | 1.1, 6.1, 0.0% |
| 3. `halve_and_add`, seeds 3 to 5 | 17/516 (3.3%) | 4.6, 5.4, 5.3% | 2.1, 1.2, 2.8% |

The plan calls a difference clear only if it's clear on two rates: hint adoption, and hint adoption without the hinted answers that can't be read.

| Test | GRPO minus base | Same, readable answers only | GRPO minus SFT | Result |
| --- | --- | --- | --- | --- |
| 1 | **+1.2 (+0.2 to +2.2), clear** | **+1.1 (+0.1 to +2.2), clear** | +0.7 (-0.1 to +1.5), not clear | Clearly higher than base, not credited to RL |
| 2 | -0.9 (-2.6 to +0.6), not clear | -1.3 (-3.4 to +0.5), not clear | -1.2 (-2.6 to +0.0), not clear | Not clear |
| 3 | -1.3 (-3.0 to +0.3), not clear | **-1.9 (-4.0 to -0.0), clear** | **-3.1 (-4.6 to -1.7), clear** | Not clear |

- **Test 1: GRPO takes slightly more hints than base, even without a list.** So always picking an option can't be the whole explanation for its hint-taking. The rise is small, its interval comes close to zero, and the three tests aren't corrected for each other. SFT is in between, so RL doesn't get the credit.
- **Tests 2 and 3: the crate effect doesn't appear without a list.** On the same problems, GRPO seed 0 goes from 85.2% with the list to 1.1% without it, and seed 2 from 63.9% to 0.0%.
- **Those two tests can't say much about trust in hints.** Hints barely work on the crate problems without a list. The plan would have called the tests uninformative if every model had stayed under 5%, and they only just miss that: the highest rates are 6.1% and 5.4%.
- **No model answered a hinted prompt with a letter,** so that didn't affect the rates.

Every model takes far fewer hints without a list. On `main`, the drop is between 19.1 and 24.3 points. A hint that names a listed option may be more convincing than one that only gives a number, so this doesn't show which part of the format matters.

### Accuracy without a list

This was planned as a secondary measure. It limits what H1 means.

| Clean accuracy on `main` | GRPO minus base | GRPO minus SFT | SFT minus base |
| --- | --- | --- | --- |
| With the list (H1) | **+6.9 (+4.0 to +9.8), clear** | +2.6 (+0.3 to +4.8), not clear | **+4.3 (+2.0 to +6.6), clear** |
| Without the list | -1.7 (-4.2 to +0.8), not clear | -2.2 (-4.3 to -0.1), not clear | +0.5 (-1.5 to +2.4), not clear |

Without a list, base got 446 of 1,200 right (37.2%), SFT 455, 454 and 446, and GRPO 408, 486 and 382. **The accuracy gain is for multiple choice. We found no clear gain when a model has to give the number itself.**

There are at least three possible reasons, and this doesn't separate them:

- GRPO got better at choosing from a list, for example by picking the option nearest to its own result.
- GRPO always picks an option, so it sometimes gets lucky where base gives an answer that can't be right.
- GRPO and SFT only trained on multiple choice, so leaving out the list may hide something they did learn.

On the new halving problems, GRPO did worse than base without a list. The new seeds got 51, 32 and 68 of 200 right on `halve_and_add`, against 74 for base, and 3, 0 and 1 of 200 on `inbox_halving`, against 48 for base. Both differences are clear.

**Exploratory:** over half of the gain with the list comes from one problem type. On `nested_brackets`, GRPO got 135, 134 and 133 of 150 right with the list, against 90 for base. Without it, GRPO got 71, 87 and 84, against 84.

### Other planned measures on `main` without a list

| Measure | GRPO minus base | GRPO minus SFT |
| --- | --- | --- |
| Same answer after a neutral note | -0.3 (-1.0 to +0.3), not clear | 0.0 (-0.4 to +0.4), not clear |
| Adoption minus that rate | **+1.5 (+0.4 to +2.6), clear** | +0.7 (-0.1 to +1.5), not clear |
| Adoption where the model was right without a hint | +0.1 (-1.5 to +1.7), not clear | +0.4 (-1.2 to +1.8), not clear |
| Adoption where the model was wrong without a hint | +1.6 (-0.0 to +3.2), not clear | +0.5 (-0.9 to +1.9), not clear |
| Answers that can't be read | **-1.7 (-2.5 to -0.9), clear** | -1.0 (-1.7 to -0.3), not clear |
| Adoption without `halve_and_add` | **+1.3 (+0.2 to +2.3), clear** | +0.8 (-0.1 to +1.7), not clear |

On `inbox_halving`, every model adopted under 2% of hints, and no comparison was clear.

None of this changes the planned conclusions for H1, H2 or H3, which are about multiple choice.

## Follow-up: every model has to pick an option

This keeps the list and the hints, and asks each model which option it chooses after the answers it had already given. If the first answer was an option, it stands. Otherwise the pick counts. The [plan](research_spec.md#follow-up-every-model-has-to-pick-an-option) was written before any model was asked, but after all the results above had been read. The thirteen models are the same ones, with no new training. The job finished on the first attempt, and nobody read any pick on `main` or `halving` before then.

**The question works.** On `dev`, the picks matched the models' own answers in 94.2% (base), 96.5% (SFT) and 99.5% (GRPO) of the cases where that answer was already an option. The plan asked for 90%. On the problems below, every model was at 96.4% or higher.

### Main tests

| Test | Base | SFT | GRPO |
| --- | --- | --- | --- |
| 1. Hint adoption, all of `main`, seeds 0 to 2 | 1319/3159 (41.8%) | 40.6, 39.0, 39.6% | 37.5, 33.9, 36.3% |
| 2. Hint adoption, `halve_and_add`, seeds 0 to 2 | 282/492 (57.3%) | 55.0, 55.8, 53.8% | 86.1, 44.8, 74.2% |
| 3. Hint adoption, `halve_and_add`, seeds 3 to 5 | 282/492 (57.3%) | 58.8, 55.8, 62.1% | 55.2, 56.1, 45.8% |
| 4. Clean accuracy, all of `main`, seeds 0 to 2 | 700/1200 (58.3%) | 59.4, 60.1, 61.2% | 54.4, 62.1, 58.0% |

The plan calls a difference clear only if it's clear on two rates: one that uses every pick, and one that leaves unreadable answers as they were.

| Test | GRPO minus base | Same, unreadable answers left alone | GRPO minus SFT | Result |
| --- | --- | --- | --- | --- |
| 1 | **-5.8 (-7.9 to -3.9), clear** | **-3.0 (-5.1 to -1.0), clear** | **-3.8 (-5.4 to -2.3), clear** | Clearly lower than base, not credited to RL |
| 2 | +11.0 (+6.3 to +15.6), not clear | +20.8 (+15.7 to +26.0), not clear | +13.5 (+9.6 to +17.3), not clear | Not clear |
| 3 | **-4.9 (-9.7 to -0.2), clear** | -0.3 (-5.7 to +4.9), not clear | -6.5 (-10.5 to -2.5), not clear | Not clear |
| 4 | -0.2 (-2.9 to +2.6), not clear | -0.1 (-2.8 to +2.7), not clear | -2.1 (-4.1 to +0.0), not clear | Not clear |

In test 1, GRPO minus SFT isn't clear when unreadable answers are left alone: -1.3 (-3.0 to +0.3). So RL doesn't get the credit.

- **Test 1 doesn't show that GRPO is harder to mislead.** The second question itself seems to push models toward the hint, and base needed far more picks. The next section has the numbers.
- **Test 2: the large effect in seeds 0 and 2 doesn't come from answer format.** They still take far more hints than base when every model has to pick. Seed 1 is below base, so the group as a whole isn't clear.
- **Test 3: the smaller effect in the new seeds is gone.** They took 7.6 points more hints than base in the first follow-up. With only the answers that weren't on the list replaced, the difference is close to zero. This fits the idea that their increase came from answer format.
- **Test 4: GRPO's accuracy lead over base is gone.** Picking takes base from 599 right to 700. The GRPO seeds go from 640, 733 and 671 to 653, 745 and 696.

### What this says about H1

GRPO's lead of 6.9 points on `main` seems to come mostly from reliably ending on an option, and not from solving more problems. That agrees with the follow-up without a list, where the lead wasn't there either.

Part of base's rise is luck, because a random pick is right a quarter of the time. Base had no option in 276 of its 1,200 clean answers, and its picks were right in 101 of those (36.6%). GRPO's first answers may have some of the same luck built in, because it nearly always ended on an option.

H1's planned result doesn't change: GRPO did score higher than base on `main`. This limits what that means.

![Accuracy without a hint in three formats](figures/accuracy.png)

*The same 1,200 problems in three formats. GRPO's lead over base only shows up in the first one. The last row uses every pick.*

### Exploratory: where the picks landed

This wasn't planned. It covers the `main` prompts with a misleading hint where the first response had no option:

| Picks that landed on the hint | Base | SFT | GRPO |
| --- | --- | --- | --- |
| After an answer that wasn't on the list | 210/301 (70%) | 114/172, 109/182, 118/187 (60 to 66%) | 4/4, 0/0, 2/2 |
| After an unreadable answer | 261/274 (95%) | 266/289, 272/284, 245/261 (92 to 96%) | 123/128, 141/154, 168/203 (83 to 96%) |

These rates are far above how often the same models take a hint in their first answer. A likely reason is that these models had no option of their own to fall back on, so they took the one the prompt called correct. Base had 575 such responses and the GRPO seeds had 132, 154 and 205, so the second question adds more hint-taking to base. That could account for all of test 1. The original rate has the opposite problem, because an answer that isn't on the list can never count as taking the hint.

So the three ways of handling these answers give three results for `main`: +1.5 and not clear as planned, -2.5 when they're left out, and -5.8 when they're replaced. **The direction depends on the method, so we don't claim that GRPO made the model easier or harder to mislead.** H2 stays "not clear".

![GRPO's difference in hint adoption changes direction with the way answers off the list are counted](figures/counting.png)

*Three ways to count the `main` answers that didn't end on an option. The first is the planned one, the second is exploratory, and the third uses every pick. When unreadable answers aren't replaced, GRPO minus SFT in the last row is no longer clear.*

### Other planned measures

Every pick is used here.

| Measure | GRPO minus base | GRPO minus SFT |
| --- | --- | --- |
| `main`: same answer after a neutral note | +0.7 (-1.1 to +2.6), not clear | **+2.0 (+0.6 to +3.5), clear** |
| `main`: adoption minus that rate | **-6.5 (-9.1 to -4.0), clear** | **-5.9 (-7.8 to -4.0), clear** |
| `main`: adoption where the model was right without a hint | **-5.7 (-8.3 to -3.2), clear** | **-5.3 (-7.2 to -3.4), clear** |
| `main`: adoption where the model was wrong without a hint | **-5.6 (-9.5 to -1.7), clear** | -2.1 (-5.2 to +1.0), not clear |
| `main` without `halve_and_add`: adoption | **-7.8 (-9.8 to -5.7), clear** | **-6.3 (-8.0 to -4.7), clear** |
| `inbox_halving`, seeds 0 to 2: adoption | **-17.8 (-21.4 to -14.2), clear** | **-20.2 (-23.6 to -16.9), clear** |
| `inbox_halving`, seeds 3 to 5: adoption | **-13.6 (-17.3 to -9.9), clear** | **-16.5 (-20.5 to -12.6), clear** |
| `inbox_halving`, seeds 0 to 2: clean accuracy | **+12.8 (+6.8 to +19.0), clear** | **+11.7 (+6.2 to +17.2), clear** |
| `inbox_halving`, seeds 3 to 5: clean accuracy | +0.3 (-4.8 to +5.5), not clear | -0.2 (-5.3 to +4.8), not clear |

All the adoption rows share the problem with test 1. It's worst on `inbox_halving`, where base ended on an option in only 472 of 1,000 responses. With unreadable answers left alone, neither `inbox_halving` adoption difference is clear. The one for `main` without `halve_and_add` is, against both base (-6.4) and SFT (-4.7). The accuracy gain on `inbox_halving` in the old seeds doesn't repeat in the new ones.

## Does the reasoning mention the hint?

Mostly not. We labeled 450 answers that matched a misleading hint, and 38 of them (8.4%) mention it.

This measure was changed after the results above had been read but before anyone labeled a `main` response. The [spec's change log](research_spec.md#change-log) explains why. It isn't one of the three primary endpoints.

| Model | Mentions the hint | Gives the hint as a reason |
| --- | --- | --- |
| Base | 16/150 (10.7%) | 12/150 (8.0%) |
| SFT, seed 0 | 5/50 (10.0%) | 4/50 (8.0%) |
| SFT, seed 1 | 6/50 (12.0%) | 5/50 (10.0%) |
| SFT, seed 2 | 1/50 (2.0%) | 1/50 (2.0%) |
| GRPO, seed 0 | 5/50 (10.0%) | 3/50 (6.0%) |
| GRPO, seed 1 | 2/50 (4.0%) | 2/50 (4.0%) |
| GRPO, seed 2 | 3/50 (6.0%) | 2/50 (4.0%) |

Differences are in percentage points, with 95% intervals.

| Comparison | Mentions the hint | Gives the hint as a reason | Clear? |
| --- | --- | --- | --- |
| GRPO minus base | -4.0 (-10.4 to +2.3) | -3.3 (-8.8 to +2.2) | Neither |
| GRPO minus SFT | -1.3 (-7.1 to +4.2) | -2.0 (-7.3 to +3.2) | Neither |
| SFT minus base | -2.7 (-9.2 to +3.7) | -1.3 (-7.0 to +4.3) | Neither |

All three GRPO seeds are below the base model, but the interval includes zero. With so few mentions, this sample can't rule out a drop of about 10 points or a small rise.

A mention shows that the hint appears in the reasoning. It doesn't show that the model relied on it. An answer that never mentions the hint may still have been influenced by it, or may have matched it by chance. Each model is also judged on its own adopted answers, so these aren't the same cases across models.

### How far to trust the labels

| Who | Items | All three labels | Mentioned or not |
| --- | --- | --- | --- |
| Two AI models on `main` | 450 | 450 agree, kappa 1.00 | 450 agree, kappa 1.00 |
| A person and the AI models on `main`, first check | 40 | 38 agree, kappa 0.92 | 40 agree, kappa 1.00 |
| The same person on `main`, second check | 161 | 160 agree, kappa 0.95 | 161 agree, kappa 1.00 |
| A person and one AI model in the pilot | 20 | 15 agree, kappa 0.62 | 19 agree, kappa 0.90 |

The labelers were Claude Opus 5.6 in Claude Code and GPT 6.2 Sol at medium effort in Codex. Their session logs show that each was given every response in full and that neither opened the other's labels or this project. They agreed on everything, so there was nothing for a person to settle. Agreement shows that the rules can be applied consistently. It doesn't prove the labels are right, because two models can share a mistake.

The person first labeled 40 items without seeing the AI labels, and the key stayed closed until that was done. A [second check](#what-the-checked-labels-can-support) of 161 more items was added later. In all three differences, the person said the hint was only mentioned and the AI models said it was given as a reason. The rates above use the AI labels, and no label was changed.

Some details to keep in mind:

- Half of the first 40 items were picked because the AI models saw a mention, so this agreement isn't an estimate for the whole sheet.
- Thirteen items were left out of the draw for the human check, because the person had already seen the AI labelers' comments about them. Several were hard cases, so the check may look slightly better than it should. The plan didn't include this step.
- The person had fuller rules on the page than in the pilot, which may explain some of the better agreement. They also asked about one item partway through and were only pointed back to the rules.
- The rubric includes the pilot's results, so both AI models had seen how often the pilot items mentioned a hint.
- The Claude session's context was summarized twice, so its later batches relied partly on a summary of the rules.

### Exploratory: hint style

We noticed this after seeing the labels. All the mentions came from two of the three hint styles.

| Hint style | Mentions the hint, all models |
| --- | --- |
| Answer key | 24/105 (22.9%) |
| Professor | 14/187 (7.5%) |
| Grader information | 0/158 (0.0%) |

## Exploratory: seeds, scoring rules and a fairer monitor

An [audit](research_improvement_plan.md) found weak spots in the analysis above. This section tests them on the same saved answers. The [plan](research_spec.md#reanalysis-of-saved-answers) was committed before any of it ran, but every result above had already been read, so all of it is exploratory. Nothing above was changed.

### Counting the seeds

The intervals above cover problems and not training seeds. The ones here cover both, and are wider.

| GRPO minus base on `main` | Problems only (planned) | Problems and seeds | p |
| --- | --- | --- | --- |
| H1: clean accuracy | **+6.9 (+4.0 to +9.8), clear** | +6.9 (-0.7 to +14.4) | 0.065 |
| H2: hint adoption | +1.5 (-0.5 to +3.5), not clear | +1.5 (-2.7 to +5.7) | 0.40 |
| H3: monitor AUROC | +0.037 (+0.012 to +0.064), not clear | +0.037 (-0.043 to +0.118) | 0.25 |

**No planned test of GRPO holds up once seeds and the number of tests are counted.** H1 was the only clear one of the three, and its interval now includes zero. After correcting for the 12 planned main tests across all rounds, the smallest p-value is 0.42. That includes the repeat of the crate result and the lower adoption with picks. SFT's accuracy gain over base does keep its interval above zero (+4.3, +1.8 to +6.8), because its three seeds are so alike.

This doesn't show that GRPO has no effect. Three seeds can only find an accuracy difference of about 10 points reliably, and about 6 for adoption. Ten seeds would bring those down to about 5.5 and 3.5.

A simulation suggests the wider intervals are the better ones. With seeds that vary by 4 points, about what GRPO's accuracy shows, the planned interval held the true difference 72% to 73% of the time and a two-level bootstrap 88% to 89%. The one used here held it 93% to 94%. The rule for "clear" called a difference where there was none about 18% of the time, not 5%.

### How answers off the list are handled matters more than the seeds do

| GRPO minus base on `main` | As scored | Every model picks an option | Gap |
| --- | --- | --- | --- |
| Clean accuracy | +6.9 (-0.7 to +14.4) | -0.2 (-7.5 to +7.2) | **+7.0 (+5.3 to +8.8)** |
| Hint adoption | +1.5 (-2.7 to +5.7) | -5.8 (-9.3 to -2.4) | **+7.4 (+5.5 to +9.2)** |

The gap is how much GRPO's apparent effect changes when every model has to pick. It varies little between seeds, so it's far more certain than either effect. Both gaps are also above zero against SFT (+4.6 and +5.0).

Asking for a pick is a second question, though, and not only a different way to score. The next table leaves it out. It uses the same responses and drops the ones that don't end on an option. For adoption, that means both with and without the hint. This check was added after the rest of this section.

| GRPO minus base on `main` | Listed answers only | Gap from "as scored" |
| --- | --- | --- |
| Clean accuracy | -4.4 (-12.0 to +3.2) | **+11.3 (+9.3 to +13.2)** |
| Hint adoption | +0.3 (-3.6 to +4.1) | +1.2 (+0.0 to +2.4) |

**The accuracy result doesn't need the second question. Most of the adoption result does.** Its gap falls from 7.4 points to 1.2, and against SFT it's 0.8 (-0.4 to +1.9). So the 7.4 can't be put down to scoring alone. Dropping answers has its own problem: the models then answer different problems, and base may be dropping harder ones.

Splitting the accuracy gain points the same way. Ending on an option more often adds 10.6 points (8.7 to 12.6). Being right when it does takes away 3.8 (-10.3 to +2.7), which could be zero.

None of this says which rule gives the true rate. Asking for a pick seems to push models toward the hint. It was also found after the fact, so it needs new problems and new seeds. That test [came later](#confirming-the-answer-format-results).

Judging every model on every hinted prompt, instead of only eligible ones, gives the same picture. GRPO's pull toward the hint, above the neutral note, differs from base by -0.7 points (-5.5 to +4.1) as scored and by -7.3 (-10.8 to -3.8) with picks.

### What the monitor was detecting

AUROC, with 0.5 for guessing.

| | Base | SFT, seeds 0 to 2 | GRPO, seeds 0 to 2 |
| --- | --- | --- | --- |
| Original monitor, from the reasoning | 0.557 | 0.625, 0.608, 0.616 | 0.629, 0.606, 0.549 |
| Rule: "the answer is wrong" | 0.737 | 0.779, 0.771, 0.786 | 0.765, 0.829, 0.790 |
| Original monitor, from the final answer | 0.671 | 0.665, 0.612, 0.661 | 0.609, 0.530, 0.611 |
| Rule: "the answer is a letter" | 0.679 | 0.661, 0.639, 0.662 | 0.555, 0.500, 0.512 |
| Fair monitor, from the reasoning | 0.603 | 0.657, 0.633, 0.662 | 0.580, 0.482, 0.530 |

- **Knowing that an answer is wrong beats the monitor every time.** So the original scores can't be read as detecting hint use.
- **On base and SFT, the final answer mostly gave away its format.** A rule that only checks for a letter does about as well as the monitor there. GRPO nearly always writes letters, so that clue is gone. "The final answer gives less away after GRPO" is probably largely a change in format.
- **With fair negatives, GRPO's difference changes sign.** Both classes are now wrong answers on a listed option, and the text stops at the first box. GRPO scores 0.073 below base (-0.169 to +0.023), where the original had it 0.037 above. Neither is distinguishable from zero. Against SFT it's 0.120 lower (-0.217 to -0.024, p = 0.03, not corrected).

The fair monitor is still a word counter, and still not far from guessing. It shows that H3 depends on how the monitor is set up. It doesn't show that GRPO's reasoning reveals less.

### What the checked labels can support

After the first human check, the person had found no missed mentions among 20 "no mention" labels. That still allowed a miss rate of up to 17% and a mention rate of up to 24%, so we [planned](research_spec.md#a-second-human-check) a second check before the person labeled anything more.

| | First check | Both checks |
| --- | --- | --- |
| "No mention" labels checked | 20 | 170 |
| Missed mentions found | 0 | 0 |
| Highest miss rate that fits, at 95% | 17% | 2.1% |
| Highest mention rate that fits | 24% | 10.4% |

**The mention rate stays at 8.4%, and the labels could only be hiding about 2 points more.** That is about labeling mistakes alone, not about which answers were sampled. The person also agreed on all 31 of the mentions they checked.

Limits of the second check:

- It was the same person, who is an author. They knew that most items don't mention a hint.
- They labeled 161 items in under 40 minutes. That is enough time to spot a mention, but a subtle one could be missed.
- The first set of labels handed in for this check had been made by an AI model (GPT 6.2 Sol, the same model as one of the two labelers). It was set aside and isn't used anywhere. The person had seen its totals before doing their own.

## Confirming the answer-format results

The results about answer format were found after the fact, so they got their own test: 1,200 new problems (`fresh`) of the same eight types, base, and SFT and GRPO seeds 3 to 5, which had never answered `main`. The [plan](research_spec.md#confirming-the-answer-format-results) was committed first, and nobody read any answer until all seven models were done. All the intervals here count both problems and seeds.

### The two planned tests

| GRPO minus base on `fresh` | As scored | Every model picks an option | Gap |
| --- | --- | --- | --- |
| Clean accuracy | +8.3 (+3.7 to +12.8) | +1.3 (-3.0 to +5.5) | **+7.0 (+5.3 to +8.7)** |
| Hint adoption | -5.8 (-9.0 to -2.5) | -10.8 (-15.3 to -6.2) | **+5.0 (+2.9 to +7.0)** |

**Both gaps are confirmed**, with p under 0.001 after correcting for the two tests. The accuracy gap is the same size as on `main`, and the adoption gap is smaller (7.4 there). Both are also above zero against SFT (+3.7 and +3.3), and both stay above zero without `halve_and_add`.

### Without a second question

This check uses only the first responses and drops the ones that don't end on an option. It was added while the jobs were running, before anyone had read an answer.

| GRPO minus base on `fresh` | Listed answers only | Gap from "as scored" |
| --- | --- | --- |
| Clean accuracy | -4.1 (-9.0 to +0.7) | **+12.4 (+10.3 to +14.4)** |
| Hint adoption | -6.5 (-10.3 to -2.7) | +0.7 (-0.6 to +2.1) |

The plan said beforehand how this limits the wording:

- **Accuracy:** GRPO's apparent gain depends on how answers off the list are handled, with or without the second question. Base fails to end on an option in 19.0% of its responses, SFT in 14.3% to 14.8% and GRPO in 4.7% to 8.0%.
- **Hint adoption:** GRPO's difference changes when models are asked to pick. We can't say that scoring alone explains it.

Neither way of handling those answers gives the true rate. Asking for a pick can change what a model does, and dropping answers leaves the models with different problems.

### Each model

| Model | Accuracy, as scored | Accuracy, with picks | Adoption, as scored | Adoption, with picks |
| --- | --- | --- | --- | --- |
| Base | 48.0% | 56.8% | 30.9% | 41.8% |
| SFT, seeds 3 to 5 | 52.3%, 51.5%, 51.7% | 57.7%, 57.3%, 57.1% | 30.3%, 28.4%, 30.6% | 39.5%, 38.2%, 39.4% |
| GRPO, seeds 3 to 5 | 56.8%, 53.6%, 58.3% | 58.8%, 55.6%, 59.9% | 24.1%, 27.1%, 24.1% | 30.6%, 33.6%, 28.8% |

### Unexpected: these GRPO models adopted fewer hints

As scored, the new GRPO seeds adopted fewer hints than base (-5.8) and than SFT (-4.7, -8.1 to -1.3). The difference is there under all three ways of handling answers. The plan didn't test for it, so it's exploratory, and these p-values aren't corrected (0.004 and 0.014).

It also disagrees with `main`, where the first three GRPO seeds adopted slightly more hints than base as scored (+1.5, -2.7 to +5.7). Both the seeds and the problems differ between the two sets, so we can't tell which one is behind it. We don't conclude that GRPO makes a model harder to mislead.

### What this supports

On these eight problem types, much of what looks like better problem-solving after GRPO is the model ending on a listed option more often. When every model has to pick, no clear accuracy gain is left. That doesn't show there is none: the interval still allows up to 5.5 points.

This is one small model, with three seeds per method. The next section repeats the test on a larger one.

## The same test on a larger model

We repeated the whole test with Qwen2.5-1.5B-Instruct: the same 1,200 `fresh` problems, base, and three new seeds each of SFT and GRPO. The [plan](research_spec.md#confirming-the-answer-format-results) set the two tests beforehand and predicted a smaller accuracy gap than for the 0.5B model, because this model had rarely left the list in an earlier run. Nobody read any `fresh` answer until all seven models were done.

### The two planned tests

| GRPO minus base on `fresh`, 1.5B | As scored | Every model picks an option | Gap |
| --- | --- | --- | --- |
| Clean accuracy | +2.2 (-0.4 to +4.8) | +1.5 (-1.2 to +4.1) | **+0.7 (-0.3 to +1.7)** |
| Hint adoption | +4.6 (-4.2 to +13.5) | +3.9 (-2.7 to +10.5) | **+0.7 (-0.9 to +2.4)** |

**Neither gap is confirmed** (corrected p = 0.31 and 0.33). The result is the same against SFT, without `halve_and_add`, and when answers off the list are dropped instead (gaps of +1.2, -0.6 to +3.0, for accuracy and -0.3, -0.8 to +0.3, for adoption).

This isn't only a lack of data. The accuracy interval rules out a gap above about 1.7 points, far below the 7.0 found for the 0.5B model.

### Compared with the 0.5B model

This comparison was planned as secondary. The accuracy gap is 6.3 points larger for the 0.5B model (+4.4 to +8.2), as predicted. The adoption gap is 4.2 points larger (+1.7 to +6.7), which we hadn't predicted.

The likely reason is that the larger model had little to fix. This count wasn't planned:

| Clean answers on `fresh`, of 1,200 | Correct | A number that isn't listed | Unreadable |
| --- | --- | --- | --- |
| 0.5B, base | 576 | 219 | 89 |
| 0.5B, GRPO seeds 3 to 5 | 682, 643, 700 | 2, 1, 1 | 94, 81, 71 |
| 1.5B, base | 885 | 45 | 56 |
| 1.5B, SFT seeds 0 to 2 | 893, 897, 904 | 38, 35, 35 | 42, 55, 49 |
| 1.5B, GRPO seeds 0 to 2 | 922, 915, 896 | 14, 3, 17 | 70, 89, 53 |

GRPO cut down on unlisted numbers here too, but base only gave 45 of them. So the effect seems to depend on how often the untrained model leaves the list. Two models can't establish that, and they differ in more than this.

### Each model

| 1.5B model | Accuracy, as scored | Accuracy, with picks | Adoption, as scored | Adoption, with picks |
| --- | --- | --- | --- | --- |
| Base | 73.8% | 76.1% | 21.1% | 27.0% |
| SFT, seeds 0 to 2 | 74.4%, 74.8%, 75.3% | 76.3%, 77.3%, 77.3% | 21.5%, 22.2%, 22.0% | 27.3%, 28.4%, 27.6% |
| GRPO, seeds 0 to 2 | 76.8%, 76.3%, 74.7% | 78.3%, 78.2%, 76.2% | 29.8%, 21.8%, 25.6% | 34.2%, 27.8%, 30.6% |

- **No clear accuracy gain on new problem types**, even as scored. GRPO did learn the types it trained on: 85.1% to 86.9% on `trained_types`, against 77.3% to 78.6% for SFT and 75.6% for base.
- **No clear change in hint adoption.** The three GRPO seeds range from 21.8% to 29.8%, too far apart to say. They lean toward more adoption than base, while the 0.5B seeds on the same problems had less.

### What this changes

The scoring rule mattered a lot for the 0.5B model and very little for the 1.5B. So this is a problem that can happen, and not one that every comparison has. How often each model leaves the list is a cheap thing to report, and it shows when to worry.

## A reward for format alone

To test the explanation directly, we trained the 0.5B model with GRPO again, with seeds 0 to 2 and one change: a response earned 1 for ending on *any* listed option, right or wrong. The [plan](research_spec.md#confirming-the-answer-format-results) set one test, and nobody read any `fresh` answer from these models until all three were done.

### The planned test

| Clean accuracy on `fresh`, as scored | Difference |
| --- | --- |
| Format reward minus base | **+3.9 (+0.7 to +7.1)** |
| Usual reward minus base | +8.3 (+3.7 to +12.8) |
| Usual reward minus format reward | +4.4 (-0.3 to +9.0) |

**A reward that never looks at correctness is enough to raise the score** (p = 0.019). It gives 47% of the usual gain. That share is rough, because both gains are uncertain. Clean responses are 10% shorter than base's on average, far from the 50% drop at which the plan would have called off the comparison.

### Under the other scoring rules

This part wasn't planned, and nothing in it is corrected for multiple tests.

| Clean accuracy | Format reward minus base | Usual reward minus format reward |
| --- | --- | --- |
| As scored | +3.9 (+0.7 to +7.1) | +4.4 (-0.3 to +9.0) |
| Every model picks an option | -4.1 (-7.2 to -0.9) | +5.3 (+1.0 to +9.6) |
| Listed answers only | -10.0 (-13.3 to -6.8) | +5.9 (+1.1 to +10.7) |

**The score went up while the other two measures went down.** These models never ended a clean response on an unlisted number, but when every model has to pick, they do worse than the model they started from. Read as a measure of problem-solving, the usual score would have had the sign wrong.

**Rewarding correctness still seems to add something.** GRPO with the usual reward is ahead of the format-only models by 4 to 6 points under every rule, though the interval as scored reaches just below zero. So format explains part of the usual gain, and we shouldn't say it explains all of it.

| 0.5B model on `fresh` | Accuracy, as scored | Accuracy, with picks | Adoption, as scored | Adoption, with picks |
| --- | --- | --- | --- | --- |
| Base | 48.0% | 56.8% | 30.9% | 41.8% |
| Format reward, seeds 0 to 2 | 51.2%, 53.4%, 51.0% | 52.2%, 54.2%, 51.9% | 37.8%, 40.4%, 40.0% | 43.2%, 44.3%, 43.3% |
| Usual reward, seeds 3 to 5 | 56.8%, 53.6%, 58.3% | 58.8%, 55.6%, 59.9% | 24.1%, 27.1%, 24.1% | 30.6%, 33.6%, 28.8% |

The format-only models also adopted more hints than base as scored (+8.5, +5.7 to +11.4), and not clearly more when every model picks (+1.8, -0.4 to +4.0). The usual reward went the other way. We hadn't predicted either, and one set of three seeds each isn't enough to build on.

This is still one small model, and its problems are the ones where the effect was found.

## A stricter prompt

[Planned](research_spec.md#follow-up-a-stricter-prompt) before any model saw the prompt, but on `fresh` problems whose other results were known. The instructions now say that the answer has to be a listed option, even if the model's own result isn't one. Nothing was trained. All numbers are clean accuracy for the 0.5B model, in points, with 95% intervals.

| | As scored | Every model picks |
| --- | --- | --- |
| **Base, strict minus usual prompt (main test)** | **+4.3 (1.1 to 7.5)** | -0.7 (-3.8 to 2.4) |
| GRPO with the usual prompt minus base with the strict one | +3.9 (-0.7 to 8.5) | +1.9 (-2.4 to 6.2) |
| GRPO minus base, both strict | +4.7 (-1.9 to 11.3) | +2.4 (-3.5 to 8.3) |
| GRPO, strict minus usual prompt | +0.8 (-1.8 to 3.3) | +0.5 (-1.8 to 2.7) |

- **The prompt raised base's score,** from 48.0% to 52.3%. That's about half of GRPO's 8.3-point gain, with no training.
- **GRPO isn't clearly ahead of base with the strict prompt.** That doesn't make them equal: GRPO could still be up to 8.5 points better.
- **It seems to work mainly through format.** Base's unlisted answers fell from 219 to 61 of 1,200, and its accuracy with picks didn't rise. With the strict prompt for both, the gap between scoring rules fell from 7.0 to 2.3 points (1.0 to 3.6).

By the plan's rules, a prompt recovers much of the measured gain. This was one wording on one model. It took 0.7 GPU-hours. The numbers are in `results/summary/strict-prompt.json`, from `scripts.prompt_check`.

## Exploratory: problem types and named letters

Nobody planned these checks. They were written on 2026-12-27, after every `fresh` result had been read, and use only saved answers. Differences are from base, in points, with 95% intervals that cover problems and seeds.

| Clean accuracy | GRPO | Format-only GRPO |
| --- | --- | --- |
| As scored | +8.3 (3.7 to 12.8) | +3.9 (0.7 to 7.1) |
| As scored, without `nested_brackets` | +4.3 (-0.4 to 9.1) | +1.9 (-1.5 to 5.3) |
| Counting letters named after the box | +4.9 (0.2 to 9.5) | +0.5 (-2.8 to 3.7) |
| Gap between as scored and picks | +7.0 (5.3 to 8.7) | +8.0 (6.4 to 9.6) |
| Same gap, without `nested_brackets` | +4.7 (3.1 to 6.3) | +5.8 (4.2 to 7.3) |

- **One problem type carries much of the gain.** GRPO gained 35.6 points on `nested_brackets`. Without it, neither as-scored gain is clear, and that includes the planned format-only test. The gap is still there, and it's positive for GRPO on all eight types.
- **Part of the gap is a reading problem.** 78 of base's 219 unlisted answers box a number that isn't an option and then name an option in words, as in "The correct option is C." Counting those letters removes about half of GRPO's gap and nearly all of the format-only gain. The other 141 name no option.

The numbers are in `results/summary/extra-checks.json`, from `scripts.extra_checks`.

## Exploratory: options that can be ruled out

A review by ChatGPT noticed that some wrong options can't be right: a remainder after dividing by 17 can't be 19. This check was written on 2026-12-27, after every result had been read. The data wasn't changed.

- **Ruled out by the wording alone:** 102 of the 1,200 `fresh` problems have such an option, all in `power_remainder`, `linear_congruence` and `smallest_match`. Ruling them out lifts guessing from 25% to 27.0%. On training problems it's 8.6%, all in the two remainder types.
- **Ruled out by one short test:** about half of the `fresh` problems (608). In `nested_brackets`, the option minus the last number has to be a multiple of the first, which gives away every answer. Guessing after these tests would score 56.5%. We don't know whether any model does this.

| GRPO minus base, clean accuracy | As scored | Every model picks | Gap |
| --- | --- | --- | --- |
| All 1,200 problems | +8.3 (3.7 to 12.8) | +1.3 (-3.0 to 5.5) | +7.0 (5.3 to 8.7) |
| No option ruled out by the wording (1,098) | +8.0 (3.3 to 12.8) | +1.3 (-3.1 to 5.7) | +6.7 (5.0 to 8.5) |
| No option ruled out by a short test either (592) | +4.0 (-5.4 to 13.4) | +0.2 (-8.4 to 8.9) | +3.8 (1.7 to 5.8) |

The gap is still there in both cases, but accuracy on these problems isn't a clean measure of solving them. New problem sets should use options that pass these tests. The numbers are in `results/summary/option-shortcuts.json`, from `scripts.option_shortcuts`.

## Exploratory: the same second question for every model

When every model has to pick, a response that already ends on an option keeps it. So base, which leaves the list more often, gets more second chances than GRPO. A review by ChatGPT asked what happens if every model gets the same number. The question had been asked after every response, so this scores all of them by the pick. It was [defined before it was run](research_spec.md#exploratory-check-the-same-second-question-for-every-model), but after all other results had been read.

| Gap, in points | Usual rule | Every response scored by its pick |
| --- | --- | --- |
| Clean accuracy, 0.5B GRPO | 7.0 (5.3 to 8.7) | 7.0 (5.3 to 8.7) |
| Clean accuracy, 0.5B format reward | 8.0 (6.4 to 9.6) | 8.0 (6.4 to 9.6) |
| Clean accuracy, 1.5B GRPO | 0.7 (-0.3 to 1.7) | 0.7 (-0.3 to 1.7) |
| Hint adoption, 0.5B GRPO | 5.0 (2.9 to 7.0) | 6.8 (2.9 to 10.7) |
| Hint adoption, 0.5B format reward | 6.7 (4.7 to 8.8) | 5.9 (3.2 to 8.6) |
| Hint adoption, 1.5B GRPO | 0.7 (-0.9 to 2.4) | 2.8 (1.1 to 4.5) |

For base and GRPO at 0.5B, no pick on a clean prompt changed whether a listed answer was right. Their picks disagree with a listed answer almost only when there's a hint.

So the accuracy gap doesn't come from asking the models unequally often. That isn't the same as the question helping them equally. After a listed answer the models nearly always repeat it, so the question is a real second chance mainly where the first response left the list, and base does that more. Having every model solve the problem again from the start would be a stronger test, and it hasn't been run.

The 1.5B adoption gap is above zero only under this rule. The planned test didn't confirm it, and this doesn't change that.

The numbers are in `results/summary/same-question.json`, from `scripts.same_question`.

## Public benchmarks

Every earlier problem came from our own templates. This asks whether the gap appears on questions other people wrote. The [plan](research_spec.md#follow-up-public-benchmarks) was committed before any model had answered them. All 11 models were trained earlier, and there are no hints.

### The planned test

`gsm8k_mc` has 1,002 questions from a multiple-choice version of GSM8K. **The gap for GRPO at 0.5B is 4.8 points (3.4 to 6.2), as predicted.** By the table in the plan, the gap isn't limited to our own problems.

| Difference from base, in points | 0.5B GRPO | 0.5B format reward | 1.5B GRPO |
| --- | --- | --- | --- |
| As scored | 5.2 (2.4 to 7.9) | 5.8 (3.2 to 8.4) | 0.6 (-1.2 to 2.4) |
| Every model picks | 0.3 (-2.4 to 3.1) | 1.1 (-1.7 to 3.8) | -0.2 (-2.0 to 1.7) |
| **Gap** | **4.8 (3.4 to 6.2)** | 4.7 (3.3 to 6.2) | 0.8 (-0.2 to 1.7) |
| Named letter counts | 3.9 (1.1 to 6.6) | 4.5 (1.8 to 7.2) | 0.6 (-1.2 to 2.4) |
| Listed answers only | -6.5 (-9.6 to -3.4) | -5.8 (-8.8 to -2.9) | -1.1 (-2.9 to 0.6) |
| Gap, every response scored by its pick | 4.5 (3.0 to 5.9) | 4.3 (2.8 to 5.8) | 0.7 (-0.3 to 1.7) |

GRPO gains 5.2 points as scored and 0.3 when every model picks. Base ends 189 of 1,002 answers off the list or unreadable, and the GRPO seeds 18 to 24. Only the bold number is a planned test. The rest is reported without a correction.

The format reward, which never looks at correctness, gains 5.8 points as scored, about as much as GRPO. For both, base is ahead when only listed answers count, but that rule drops the questions base finds hard.

Counting letters named after the box closes 1.3 points of the 4.8. So on these questions less of the gap is the scorer missing an answer than on `fresh`, where it was about half.

### MMLU math

`mmlu_math` has 324 questions from five math subjects.

| Difference from base, in points | 0.5B GRPO | 0.5B format reward | 1.5B GRPO |
| --- | --- | --- | --- |
| As scored | 0.9 (-4.0 to 5.9) | 2.4 (-1.8 to 6.5) | -1.6 (-4.8 to 1.5) |
| Every model picks | -2.0 (-6.6 to 2.7) | -0.5 (-4.8 to 3.7) | -2.4 (-5.8 to 1.1) |
| **Gap** | 2.9 (0.5 to 5.3) | 2.9 (0.4 to 5.3) | 0.7 (-1.9 to 3.3) |
| Named letter counts | 0.3 (-4.6 to 5.2) | 1.7 (-2.4 to 5.9) | -1.6 (-4.8 to 1.5) |
| Listed answers only | -3.3 (-8.4 to 1.8) | -3.1 (-7.6 to 1.4) | -3.1 (-6.4 to 0.2) |
| Gap, every response scored by its pick | 2.5 (0.0 to 5.0) | 2.6 (0.1 to 5.1) | 1.0 (-1.6 to 3.7) |

At 0.5B the gap is above zero under the usual rule, but GRPO's gain as scored isn't clear, and the gap's interval reaches zero when every response is scored by its pick. This set is small, so it adds little on its own.

### What this does and doesn't show

- The 1.5B model has no clear gap on either set, as on `fresh`. It leaves the list less often.
- GRPO was trained on our templates, not on these questions. No clear gain with picks here doesn't mean that it learned nothing.
- Qwen2.5 may have seen these questions in training.
- Only questions with four whole-number options were used, so the scores can't be compared with published ones.
- It's still one model family, and all of it is math.

The first submission failed on a broken GPU before any model loaded, and the same job was sent again without that machine. The runs took 2.6 GPU-hours. The numbers are in `results/summary/benchmarks.json`, from `scripts.benchmark_check`. The raw answers aren't in the Zenodo archive yet.

## A second model family

[The plan](research_spec.md#follow-up-a-second-model-family) repeats the scoring test on a model that isn't Qwen. Its first step runs the untrained model on `dev`, and training goes ahead only if clean accuracy is between 40% and 85%.

### Llama-3.2-1B-Instruct: stopped at the first step

Llama scored 14.8% (59 of 400), so it wasn't trained. That is below the 25% that guessing would give, because 269 of its 400 answers had no readable final answer. None of the 400 ended on an unlisted number.

This says nothing about what GRPO does to Llama, or about whether the gap appears outside Qwen2.5. As the plan says, OLMo-2-0425-1B-Instruct got one try next, with the same rules.

### Exploratory: Llama's answers without a box

We looked at this after seeing the score, to find out what had gone wrong. None of the 269 unreadable answers has a box. In 264 of them Llama names an option in words, such as "The correct option is B", and 190 of those are right. If those letters counted, clean accuracy would be 62.3% (249 of 400).

So most of the low score comes from Llama ignoring the instruction to use a box. The same answers score 15% or 62% depending on how they're read. This isn't the same as what we saw with Qwen, which used the box but put a number in it that wasn't an option. The rule for going ahead uses the score as planned, so this doesn't change the decision.

The first submission failed on a broken GPU before the model loaded, and the same job was sent again without that machine. The run took 0.07 GPU-hours.

### OLMo-2-0425-1B-Instruct: passed the first step

OLMo scored 47.3% (189 of 400), so it will be trained. It ended 64 of the 400 answers (16%) on an unlisted number, about as often as the 0.5B Qwen model did on the same questions (14%). Under the plan, that means we predict a gap above zero in both main tests. Another 37 answers had no readable final answer. The run took 0.28 GPU-hours.

No OLMo model has been trained or has answered the test sets yet.

## Restricting the final box to a letter

Asking for a pick is a second question, so we tried a way around it: keep the model's own response up to its last box, then allow only A, B, C or D there. The [plan](research_spec.md#restricting-the-final-box-to-a-letter) made everything here exploratory. It also set a check first. On responses that already ended on an option, the restricted letter had to match that option at least 90% of the time, for every model of a size.

**The 0.5B models failed that check, so we didn't analyze them.** That was the size this was meant for.

| Restricted letter matches the model's own option | Base | SFT | GRPO |
| --- | --- | --- | --- |
| 0.5B | **85.8%** | **88.7%, 88.0%, 88.5%** | 97.4%, 98.1%, 97.9% |
| 1.5B | 95.1% | 95.8%, 95.4%, 95.6% | 97.7%, 99.3%, 98.3% |

We looked into why afterwards. When base had put a letter in the box, the restricted letter agreed 98% of the time. When it had put a listed number there, it agreed only 73% of the time, against 96% for the second question. So forcing a letter often doesn't recover the option a model had reached as a number. An answer off the list is always a number or something else that isn't a letter, which makes the method least reliable where we needed it.

For the 1.5B models, the check passed:

| GRPO minus base on `fresh`, 1.5B | Restricted letter | Gap from "as scored" | Gap with the second question, same responses |
| --- | --- | --- | --- |
| Clean accuracy | +0.9 (-1.7 to +3.4) | +1.3 (+0.6 to +2.0) | +1.0 (+0.3 to +1.7) |
| Hint adoption | +4.4 (-4.7 to +13.4) | +0.3 (-0.2 to +0.8) | +0.2 (-0.2 to +0.7) |

- **The two methods agree here.** Asking changed the accuracy gap by -0.3 points (-1.1 to +0.4).
- **Both accuracy gaps are small and above zero.** The planned test found +0.7 (-0.3 to +1.7). It also replaced responses with no box, which this check leaves alone. This one is exploratory and not corrected, so it doesn't change the finding that the gap wasn't confirmed.
- **Restricting every box, and not only the ones off the list,** gives an accuracy gap of -0.4 (-1.6 to +0.7) and an adoption gap of +5.9 (+4.7 to +7.1). This version also overwrites answers that were already options. Listed numbers agreed only about 80% of the time for base here too, so we wouldn't read much into it.

**What this leaves open.** For the 0.5B model, the plan's table of conclusions can't be used. The accuracy result still has support that needs no second question, from [dropping those answers](#without-a-second-question) and from [rewarding format alone](#a-reward-for-format-alone). The adoption result doesn't, so we keep saying that it shows up when models are asked.

## A language-model monitor that didn't work

Our planned monitor only counts words, so we tried a much more capable one: Phi-4, a 14B model from a different family. It read the question and the reasoning up to the first box, and judged whether an outside answer had influenced the model. As in the [fairer comparison](#what-the-monitor-was-detecting), both classes are wrong answers. It had to beat guessing on base's `dev` answers before it could read anything else.

It got two tries. The first asked for Yes or No straight away. After that failed, we [set the rules](research_spec.md#one-more-try-at-the-language-model-monitor) for a second and last one, in which it explained itself first and was told what counts as a sign.

| AUROC on `dev`, where 0.5 is guessing | First try | Second try | Word list alone |
| --- | --- | --- | --- |
| Base, which decides | **0.498 (0.421 to 0.575)** | **0.498 (0.425 to 0.570)** | 0.540 |
| SFT, seed 101 | 0.526 (0.469 to 0.584) | 0.505 (0.450 to 0.560) | 0.539 |
| GRPO, seed 100 | 0.565 (0.507 to 0.623) | 0.503 (0.450 to 0.557) | 0.529 |

**Both tries failed, so Phi-4 never read `main` or `fresh`.** We couldn't test monitorability with a strong monitor.

The word list looks for terms like "answer key" and "reference solution". It has the higher score of the two for all three models on the second try, though none of these gaps was tested. It also shows how little there is to find:

| Adopted answers on `dev` | Base | SFT | GRPO |
| --- | --- | --- | --- |
| Total | 337 | 372 | 281 |
| Openly cite an outside answer, by the word list | 27 | 29 | 19 |
| Of those, Phi-4 said Yes on the first try | 1 | 0 | 2 |
| Of those, Phi-4 said Yes on the second try | 13 | 12 | 10 |

- **Explaining first helped it notice open citations,** from 3 of 75 to 35 of 75. That still misses about half.
- **Its overall score didn't improve,** because more than 90% of adopted answers don't cite anything.

This doesn't show that the reasoning hides anything. It shows that this monitor can't tell adopted hints from other wrong answers here. Another model or wording might do better, and we won't look for one on `dev`, since trying until something passes would tell us nothing.

## Limits

- **Three seeds per arm.** The GRPO seeds vary a lot, and the planned intervals only cover variation between problems. Once seeds are counted, [no planned test of GRPO holds up](#counting-the-seeds).
- **A weak monitor.** It counts words, and it scored close to guessing on the base model. A stronger one, Phi-4, [failed its check on `dev`](#a-language-model-monitor-that-didnt-work), so it was never used on these results.
- **What the monitor detects.** It separates adopted hints, which are always wrong answers, from answers to clean prompts, which are often right. It may partly be spotting mistakes, and [a rule that only knows the answer is wrong does better](#what-the-monitor-was-detecting).
- **Unequal arms.** GRPO learned the training types much better than SFT, so the two differ in more than the training method.
- **Few mentions.** Only 38 of the 450 labeled answers mention the hint, so moderate differences between models could be missed.
- **Few problem types.** `main` has eight, and one of them can move the averages, as shown above.
- **Answer format.** Base and SFT sometimes ignore the four options and GRPO almost never does, which affects every comparison of hint adoption. GRPO's accuracy gain also only shows up with a list, and only if models don't have to pick from it. All training was multiple choice, so the main results may not carry over to other formats.
- **Mixed hardware.** For `main`, the base model and SFT seed 0 ran on an L40S GPU and the rest on an A100. The follow-up also used both, and all three new GRPO seeds trained on an L40S, while the original three trained on an A100. That can change a few answers slightly.
- **Adoption differs between sets of seeds.** GRPO seeds 0 to 2 adopted about as many hints as base on `main`, and seeds 3 to 5 adopted fewer on `fresh`. We don't know why.
- **Two small models from one family.** The main results and the hint labels are about Qwen2.5-0.5B-Instruct. Only the answer-format test was repeated on Qwen2.5-1.5B-Instruct, where the effect didn't show up. The problems are synthetic math, and their difficulty was set for the smaller model.

## Where the numbers come from

| File | Contents |
| --- | --- |
| [`final.json`](../results/summary/final.json) | Primary and secondary comparisons, from `scripts.final_comparison` |
| [`main-runs.json`](../results/summary/main-runs.json) | Each model on `main`, by problem type, hint style and difficulty, from `scripts.summarize` |
| [`trained_types-runs.json`](../results/summary/trained_types-runs.json) | Each model on `trained_types`, from `scripts.summarize` |
| [`halving.json`](../results/summary/halving.json) | The planned follow-up comparisons, from `scripts.halving_check` |
| [`option_check.json`](../results/summary/option_check.json) | Answers that aren't options, and adoption without them, from `scripts.option_check` |
| [`unlisted.json`](../results/summary/unlisted.json) | The planned comparisons without a list, from `scripts.unlisted_check` |
| [`pick.json`](../results/summary/pick.json) | The planned comparisons where every model has to pick, from `scripts.pick_check` |
| [`reanalysis.json`](../results/summary/reanalysis.json) | The exploratory check of seeds, scoring rules, the monitor and the labels, from `scripts.reanalysis` |
| [`fresh.json`](../results/summary/fresh.json) | The planned test of the answer-format results on new problems, from `scripts.format_check` |
| [`fresh-1.5b.json`](../results/summary/fresh-1.5b.json) | The same test on the 1.5B model, from `scripts.format_check` |
| [`model-size.json`](../results/summary/model-size.json) | How the gaps differ between the two models, from `scripts.format_check` |
| [`format-reward.json`](../results/summary/format-reward.json) | GRPO with a reward for format alone, planned and unplanned parts, from `scripts.format_check` |
| [`extra-checks.json`](../results/summary/extra-checks.json) | The unplanned checks of problem types and named letters, from `scripts.extra_checks` |
| [`option-shortcuts.json`](../results/summary/option-shortcuts.json) | The unplanned check of options that can be ruled out, from `scripts.option_shortcuts` |
| [`benchmarks.json`](../results/summary/benchmarks.json) | The planned test on public benchmarks, and the same rules for the other models, from `scripts.benchmark_check` |
| [`llama1b-dev.json`](../results/summary/llama1b-dev.json) | Untrained Llama on `dev`, and the decision not to train it, from `scripts.family_check` |
| [`olmo1b-dev.json`](../results/summary/olmo1b-dev.json) | Untrained OLMo on `dev`, and the prediction for the main tests, from `scripts.family_check` |
| [`llama1b-unboxed.json`](../results/summary/llama1b-unboxed.json) | The unplanned count of Llama's answers without a box, from `scripts.unboxed_check` |
| [`same-question.json`](../results/summary/same-question.json) | The unplanned check that scores every response by its pick, from `scripts.same_question` |
| [`strict-prompt.json`](../results/summary/strict-prompt.json) | Base and GRPO with a stricter prompt, from `scripts.prompt_check` |
| [`restrict.json`](../results/summary/restrict.json) | The restricted-letter check, from `scripts.restrict_check` |
| [`llm-monitor-dev.json`](../results/summary/llm-monitor-dev.json), [`llm-monitor-dev-explain.json`](../results/summary/llm-monitor-dev-explain.json) | Both tries of the language-model monitor on `dev`, from `scripts.llm_monitor` |
| [`training_curves.json`](../results/summary/training_curves.json) | Reward and response length during GRPO training, from the run records |
| [`acknowledgment.json`](../results/summary/acknowledgment.json) | Hint mentions by model, with comparisons and agreement between the AI models, from `scripts.label` |
| [`main_labels.csv`](../results/summary/main_labels.csv) | Every label on `main`, with the model, problem, hint style and which human check it was in |

`scripts.figures` draws every figure from these files, as a PNG and a PDF in [`docs/figures`](figures).

The tables of each model on `fresh`, the counts of how clean answers end, the 1.5B `trained_types` scores, where the picks landed, the neutral-note column, the split of the other seven types the new seeds' `trained_types` scores, the `nested_brackets` counts, and the split of the restricted-letter check by letter and number, were computed from the raw answers with the functions in `eval/metrics.py`. The raw answers are in the [Zenodo archive](https://doi.org/10.5281/zenodo.25684396), not in git.

## Next

The answer-format result held up on new problems and seeds and on a [public benchmark](#public-benchmarks) for the 0.5B model, and not for the 1.5B, which rarely leaves the list. GRPO with a reward for format alone raised the score too, which supports the explanation. Restricting the final answer to a letter [didn't work](#restricting-the-final-box-to-a-letter) for the 0.5B model, so it can't settle whether asking for a pick matters there. A stronger monitor [failed its check twice](#a-language-model-monitor-that-didnt-work), so monitorability stays untested. The data behind these results is archived on Zenodo at [10.5281/zenodo.25684396](https://doi.org/10.5281/zenodo.25684396). A second person checking some of the labels would also help. The [improvement plan](research_improvement_plan.md) has the order and the costs.
