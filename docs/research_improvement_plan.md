# Research improvement plan

Written on 2026-12-25, after an audit of the code, the saved responses and the docs. It asks what a skeptical reviewer would object to, and what would answer them for the fewest GPU-hours. Everything on `main` and `halving` had been read by then, so any new look at that data is exploratory. The [research spec](research_spec.md#reanalysis-of-saved-answers) holds the exact plans.

## Verdict

The original question, whether GRPO changes how well reasoning reveals hint use, gets an inconclusive answer here. It is also partly answered elsewhere, by larger studies. As a paper about that alone, this wouldn't be accepted.

The strongest result is about measurement. On these multiple-choice problems, GRPO taught the model to end on one of the options. That alone may explain its accuracy gain, and the direction of its effect on hint adoption depends on how answers off the list are counted. If this holds on new problems and a second model, it is a useful caution for work that compares trained and untrained models on hinted multiple-choice questions.

It isn't ready yet. It was found after the fact, on one 0.5B model, with three seeds per arm.

## What the audit found

Ranked by how much each one threatens the paper. "Checked" says what the finding rests on.

| # | Finding | Why it matters | Checked |
| --- | --- | --- | --- |
| 1 | The answer-format result is exploratory. It was noticed in results that had been read. | The main contribution has no confirmatory test. | Spec change log |
| 2 | One model, one size, one task format in training. | A result about RLVR can't rest on Qwen2.5-0.5B. | Configs |
| 3 | The monitor's positives are always wrong answers. 47% to 66% of its negatives are right. | Knowing only whether the answer is right would beat the monitor's 0.55 to 0.63. AUROC here can't be read as detecting hint use. | Saved responses |
| 4 | On base, 71% of positives end on a letter and 35% of negatives do. For GRPO it's 98% to 100% against 87% to 100%. | The answer-only monitor may be reading format. "The final answer gives less away after GRPO" may only mean that GRPO always writes letters. | Saved responses |
| 5 | The "reasoning only" text is cut at the last box. Up to 85% of GRPO's texts still hold an earlier box, against 2% to 9% for base. | The reasoning monitor sometimes sees an answer, and more often for GRPO. This is an implementation error in `split_trace` as the monitor uses it. | `eval/parsing.py`, saved responses |
| 6 | Intervals cover problems and not seeds. The extra rule that seeds mustn't overlap has no known error rate. | With three seeds, "clear" may be too generous or too strict, and nobody can say which. | `eval/stats.py` |
| 7 | 12 planned main tests, with no correction. | Some "clear" results may be chance. | Spec |
| 8 | GRPO met 2,000 different training problems (half an epoch). SFT met nearly all 3,827 it had (1.3 epochs). | The spec says fewer prompts per step, but not that GRPO saw about half as many problems overall. | Training records |
| 9 | SFT's loss didn't fall (0.217 to 0.221 for seed 0). It trains on text the model already writes. | SFT is a weak control. It matches exposure, not capability, so GRPO minus SFT isn't "the effect of RL". | Training records |
| 10 | A person checked 40 of 450 labels, and only 20 of the 412 marked as no mention. | Finding no misses in 20 still allows a miss rate up to about 17%. The 8.4% mention rate has that much room to be too low. | `main_labels.csv` |
| 11 | Hint adoption only counts pairs where the model's own clean answer was eligible. | Each model is judged on a different set of problems. | `eval/metrics.py` |
| 12 | Eight problem types, and one of them moves the averages. | Results are about these types, not math in general. Resampling problems doesn't cover this. | Results page |
| 13 | No automatic tests on push, no public copy of the responses, and different names in `LICENSE` and `CITATION.cff`. | Others can rerun the code but can't check the reported numbers. | Repository |

**What held up.** Training and test problems share no templates, no questions and no wording once numbers are masked. The right option and the hinted option are spread evenly over the four positions. Datasets rebuild to the same hashes. The reward reads answers exactly as evaluation does, and never sees a hint. Dependencies and model versions are pinned.

## Is it new?

Details are in the [reading notes](literature.md#update-december-2026).

| Finding | Status |
| --- | --- |
| Models follow misleading hints and rarely say so | **Reproduction**, on a much smaller model |
| RLVR doesn't reliably make reasoning easier to monitor | **Extension** of [Xiong et al.](https://arxiv.org/abs/2602.03978), who show it depends on training data, and [MacDermott et al.](https://arxiv.org/abs/2512.00218), who control for accuracy |
| Knowing whether an answer is right beats detectors of unfaithful reasoning | **Reproduction** in a new setting. [Angdembay et al.](https://arxiv.org/abs/2607.23458) report it for other signals |
| Scoring rules for multiple choice change model comparisons | **Known**, for example [Molfese et al.](https://arxiv.org/abs/2503.14996) |
| RLVR gains can come from something other than better reasoning | **Known**, for example [Shao et al.](https://arxiv.org/abs/2506.10947) |
| RLVR teaches a model to end on a listed option, and this can change the sign of its measured effect on hint adoption | **Mostly known.** This row first said "possibly new". On 2026-12-27 we found [closer papers](literature.md#closer-work-found-on-2026-12-27) showing format gains from RLVR. We still know of none about hint adoption |

The last row is worth a paper only if it is confirmed. Even then it's a measurement paper, and should be pitched as one.

## Plan

GPU-hours come from our own runs: about 3.4 per GRPO seed, 0.2 per SFT seed, 0.8 to score one trained model on 6,000 prompts and 0.1 for its picks. The project has used about 85 so far.

| Task | Priority | GPU-hours | Kind | Status |
| --- | --- | --- | --- | --- |
| A. Statistics that cover seeds and many tests | P0 | 0 | Exploratory on old data, planned for new | Done |
| B. Fair negatives and format checks for the monitor | P0 | 0 | Exploratory | Done |
| C. Uncertainty in the labels | P0 | 0 | Exploratory | Done |
| D. Confirm the format result on new problems and seeds | P0 | about 6 | **Confirmatory** | Done, both confirmed |
| E. Repeat it on Qwen2.5-1.5B-Instruct | P0 | 19.5 | **Confirmatory** | Done, neither gap confirmed |
| F. Public release of the data behind the results | P0 | 0 | | Built, not published |
| G. A person labels more answers | P0 | 0, about 2 hours of a person's time | Planned check | Done, no misses in 170 |
| H. A strong language-model monitor | P1 | 0.5 | Exploratory | Done. Failed on `dev` twice, so not used further |
| I. GRPO with a reward for format only | P1 | 13 | **Confirmatory** | Done, it raised the score |
| M. Restrict the final box to a letter, with no second question | P1 | 1.6 | Exploratory | Done. Failed its check for the 0.5B model, so it's not usable there |
| N. A stricter prompt for the untrained model | P1 | 0.7 | Planned, on known problems | Done, it recovered about half of the measured gain |
| J. Checkpoints matched on accuracy | P1 | about 4 | Exploratory | Planned |
| K. Automatic tests on push | P1 | 0 | | Done |
| L. Repeated sampling, other model families, open-ended training | P2 | 50 or more | | Later |

### What A, B and C showed

Added after running them. Details are on the [results page](results.md#exploratory-seeds-scoring-rules-and-a-fairer-monitor).

- Once seeds and the number of tests are counted, none of the 12 planned tests of GRPO hold up. H1 has p = 0.065 before any correction. The paper can't claim that GRPO improved accuracy here.
- Making every model pick an option moves GRPO's accuracy gain by 7.0 points and its adoption difference by 7.4, and that is stable across seeds. So D should give a decisive answer with three seeds.
- Asking for a pick is itself an intervention. Dropping answers off the list instead moves accuracy by 11.3 points but adoption by only 1.2. So the adoption half of the claim is much weaker than the accuracy half, and D now reports both ways.
- The original monitor loses to "the answer is wrong", and on base its answer-only version does no better than "the answer is a letter". H3 as planned didn't test monitorability.
- The mention rate could be as high as 24%, given how few labels a person had checked. G has since brought that down to 10.4%.

These support the measurement paper. They rule out the original one unless many more seeds are trained.

### What D showed

Added on 2026-12-26. Details are on the [results page](results.md#confirming-the-answer-format-results).

- Both planned gaps were confirmed on new problems and seeds: 7.0 points for accuracy and 5.0 for adoption. It took 6.0 GPU-hours.
- The accuracy gap doesn't need the second question. The adoption gap does, so the paper should lead with accuracy.
- The new GRPO seeds adopted fewer hints than base, unlike the seeds on `main`. That is exploratory and unexplained.
- E is now worth its cost. One small model is the biggest gap left.

### A. Statistics that cover seeds and many tests

- **Motivation:** the claim is about GRPO as a method, not about three particular runs.
- **Weakness:** findings 6 and 7.
- **Method:** add the spread between seeds to the uncertainty over problems, and use a t distribution because there are so few seeds. Compare it with the current interval and a two-level bootstrap on simulated data where the truth is known. Apply Holm's correction to the planned tests. Work out the smallest effect that 3, 6 or 10 seeds could detect.
- **Implementation:** `eval/stats.py`, `scripts/reanalysis.py`, tests.
- **Success:** the chosen interval covers the truth close to 95% of the time in the simulation. Results are reported whichever way they go.
- **Confounders:** three seeds give a poor estimate of spread, whatever the method.
- **Contribution:** answers the first question any reviewer would ask.

### B. Fair negatives and format checks for the monitor

- **Motivation:** a monitor of hint use has to beat a rule that only knows the answer is wrong.
- **Weakness:** findings 3, 4 and 5.
- **Method:** compare adopted answers with wrong answers on a listed option that the same model gave with no misleading hint, balanced by problem type. Cut the text at the first box. Report how well two trivial rules do: "the answer is wrong" and "the answer is a letter".
- **Implementation:** `eval/monitor.py`, `scripts/reanalysis.py`, tests. The original monitor and its numbers stay as they are.
- **Success:** we can say whether anything is left once correctness and format can't help.
- **Confounders:** a wrong option chosen without a hint may come from a harder problem than one chosen because of a hint.
- **Contribution:** either rescues H3 or shows that it was never tested. Both need reporting.

### C. Uncertainty in the labels

- **Motivation:** two AI labelers that agree on everything can share a blind spot.
- **Weakness:** finding 10.
- **Method:** exact intervals for agreement, and for how many mentions the AI labelers could have missed. Carry that through to the mention rate.
- **Implementation:** `scripts/reanalysis.py`.
- **Success:** the mention rate comes with a range that includes labeling error.
- **Confounders:** the human sample was chosen to hold more mentions than usual.
- **Contribution:** states honestly what 40 checked items can support, and how many more are needed.

### D. Confirm the format result on new problems and seeds

- **Motivation:** this is the paper's main claim.
- **Weakness:** finding 1.
- **Method:** 1,200 new problems (`fresh`) that no model has answered, with GRPO and SFT seeds 3 to 5, which were never run on `main`. The planned tests ask whether GRPO's accuracy gain and its hint-adoption difference both move when every model has to pick an option.
- **Implementation:** `configs/data/fresh.yaml`, `scripts/format_check.py`, `scripts/slurm/fresh.sbatch`. No training.
- **Success:** the two planned tests are decided by rules written in advance. A null result weakens the paper and gets reported.
- **Confounders:** same eight problem types as `main`. Asking for a pick seems to push base toward the hint, so the adoption test shows sensitivity to the scoring rule and not which rate is right.
- **Contribution:** turns the main claim from exploratory to confirmatory. Best value per GPU-hour here.

### E. Repeat it on Qwen2.5-1.5B-Instruct

- **Motivation:** a claim about RLVR needs more than one model.
- **Weakness:** finding 2.
- **Method:** same data, reward and steps, three seeds each of GRPO and SFT. First check the untrained model on `dev`. In an earlier run it answered off the list only 1.3% of the time, against 7.8% for the 0.5B model. So the format account makes a risky prediction: GRPO's accuracy gain should shrink much less here when every model has to pick.
- **Implementation:** `configs/train/grpo_1.5b.yaml`, `configs/train/sft_own_1.5b.yaml`, `scripts/slurm/qwen1.5b.sbatch`.
- **Success:** the smoke test passes, the untrained model scores between 40% and 85% on `dev`, and the planned tests are reported either way.
- **Confounders:** same family. The problems were tuned for the smaller model, so there is less room to improve.
- **Contribution:** the largest single gain in credibility, at the largest cost.
- **Result:** the accuracy gap was 0.7 points (-0.3 to +1.7), against 7.0 for the 0.5B model. The untrained 1.5B model gave 45 unlisted numbers in 1,200 clean answers, against 219. The claim is now that the scoring rule can decide a comparison when a model often leaves the list, and not that it usually does. See the [results](results.md#the-same-test-on-a-larger-model).

### F. Public release

- **Motivation:** readers should be able to recompute every number without a GPU.
- **Weakness:** finding 13.
- **Method:** bundle responses, picks, labels, configs, manifests and cleaned run records. Keep only listed fields from the records, leave logs out, and stop if any account name, machine name or home path is found.
- **Implementation:** `scripts/release.py`, tests.
- **Success:** the bundle reproduces the summary files from scratch.
- **Confounders:** none for the science. Publishing can't be undone, so it waits for approval.
- **Contribution:** needed for any artifact review.

### G. A person labels more answers

- **Motivation and weakness:** as in C.
- **Method:** a person who hasn't seen the AI labels marks 150 more items that the AI models called "no mention". A second person, not an author, would be better still.
- **Implementation:** `python -m scripts.label` already makes and scores sheets.
- **Success:** no misses in 170 items would bring the upper limit on missed mentions down to about 2%.
- **Confounders:** the author knows the hypotheses.
- **Contribution:** the only fix for shared AI bias. It can't be automated.

### H. A strong language-model monitor

- **Motivation:** a word counter can't stand for "a monitor".
- **Weakness:** the monitor is weak, and trained on the same outputs it scores.
- **Method:** Phi-4 (14B, a different model family) reads the question and the reasoning up to the first box, and says whether outside advice influenced the answer. It is never told whether there was a hint. The wording is settled on `dev`, then frozen.
- **Implementation:** `scripts/llm_monitor.py`, `scripts/slurm/llm_monitor.sbatch`.
- **Success:** beats chance on `dev` with fair negatives. If it can't, H3 can't be tested with these models and the paper says so.
- **Confounders:** it may respond to poor reasoning in general. The fair negatives limit that.
- **Contribution:** makes the monitorability half of the title defensible.
- **Result:** it didn't beat guessing on `dev` in either of two tries (AUROC 0.498 both times for base). H3 can't be tested with these models and monitors, and the paper says so. See the [results](results.md#a-language-model-monitor-that-didnt-work).

### I. GRPO with a reward for format only

- **Motivation:** the most direct test of the explanation.
- **Weakness:** we infer that format drives the gain, but never changed format on its own.
- **Method:** same GRPO setup, except that the reward is 1 for ending on any listed option, right or wrong. If this reproduces most of the multiple-choice gain, learning to be correct wasn't needed for it.
- **Implementation:** a second reward in `training/rewards.py`, `configs/train/grpo_format.yaml`, `scripts/slurm/format_reward.sbatch`.
- **Success:** the size of the gain relative to normal GRPO, with an interval, by a rule set in advance.
- **Confounders:** the untrained model already ends on an option about 83% of the time, so many groups will have equal rewards and teach nothing. The model could also learn to skip the reasoning, so length has to be reported.
- **Contribution:** moves the claim from "consistent with" to "caused by".
- **Result:** a gain of 3.9 points (+0.7 to +7.1), 47% of the usual one, with responses 10% shorter. When every model has to pick, these models do worse than base (-4.1, not planned). Format alone can raise the score, but the usual reward still does better, so it isn't the whole gain. See the [results](results.md#a-reward-for-format-alone).

### J. Checkpoints matched on accuracy

- **Motivation:** GRPO learned more than SFT, so they differ in capability as well as method.
- **Weakness:** findings 8 and 9.
- **Method:** score the saved GRPO checkpoints (steps 100 to 400) on `trained_types`, pick the one closest to SFT's accuracy there, then score that one on `fresh`.
- **Success:** training accuracies within 2 points.
- **Confounders:** an early checkpoint also has less training. It answers one objection and raises a smaller one.
- **Contribution:** a better answer to "is it the method or the capability?"

### K. Automatic tests on push

Run the tests and linter on GitHub for every push. It doesn't touch the science, but reviewers of the code will look for it.

### L. Later

Repeated sampling with separate eligibility and measurement, a second model family such as Llama or OLMo, training on open-ended problems, prompts with correct hints, and edits to the reasoning. Each is worthwhile. None is needed for the measurement paper.

## Order

1. A, B, C, F and K, which need no GPU.
2. D. If the format result fails here, stop and rethink before spending more.
3. H on `dev`, since it only needs saved answers.
4. E, then I if D held.
5. G at any point, and before writing the paper.

D, E, H and I needed approval first. All four are done.

## The paper

Working title: *When Answer Format Confounds Reasoning Monitorability: A Controlled Study of Reinforcement Learning with Verifiable Rewards*.

The title only fits if D holds and either B or H shows that format affects monitoring too. If only the adoption and accuracy parts hold, "confounds hint-adoption measurements" is the accurate version. If D fails, it's a negative result about a small model, and a workshop is the right place for it.
