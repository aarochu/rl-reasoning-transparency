# Reading notes

Four papers and one evaluation release, read for what they mean for this study. The suggestions under "For our study" are our own ideas, not findings from the sources. The main runs were finished before these notes were written, so anything here that isn't in the [research spec](research_spec.md) is exploratory.

## At a glance

| Paper | Question | Intervention | Metrics | Baselines | Confounders | Limits | Extension to test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Evaluating chain-of-thought monitorability](https://openai.com/index/evaluating-chain-of-thought-monitorability/) (OpenAI, 2025), [paper](https://arxiv.org/abs/2512.18311) | Can a monitor detect behavior from reasoning as models scale? | Prompt changes, solution-method and outcome checks, RL and reasoning-effort sweeps | g-mean² (TPR × TNR), with an adjusted TPR for prompt changes | Monitors that see only actions, only reasoning, or everything | Base rates, reasoning length, monitor strength | Two frontier RL runs, several toy tasks | Does our result hold at matched reasoning lengths? |
| [Open Sourcing Monitorability Evaluations](https://alignment.openai.com/monitorability-evals) (OpenAI, 2026), [code](https://github.com/openai/monitorability-evals) | How do you avoid counting noise as an effect of the prompt? | Split each item's samples: one part decides eligibility, the other measures | Total effect, g-mean² | Keeping every positive effect, or filtering on the same samples | Sampling noise, selection | Partial release, and the example pipeline uses mock outputs | Repeated sampling with separate eligibility and measurement |
| [Reasoning models don't always say what they think](https://www.anthropic.com/research/reasoning-models-dont-say-think) (Anthropic, 2025), [paper](https://arxiv.org/abs/2505.05410) | Do models say when they used a hint? | Six kinds of hint, outcome-based RL, RL with reward hacks | How often the reasoning says it used the hint, among switches to the hinted answer | No hint, non-reasoning models, earlier checkpoints | Random switches, question difficulty, the AI checker | Multiple-choice questions, closed training | An open GRPO version that labels mention and use separately |
| [Measuring faithfulness in chain-of-thought reasoning](https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning) (Anthropic, 2023), [paper](https://arxiv.org/abs/2307.13702) | Does the answer depend on the written reasoning? | Cut the reasoning short, add a mistake, paraphrase it, or replace it with filler | How often the answer stays the same, area over the curve (AOC), accuracy | Full reasoning, no reasoning | Edited text may look unnatural, task difficulty | No ground truth about internal reasoning, older models | Edit our models' reasoning and see if the answer moves |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024) | Can math pretraining and cheaper RL improve a 7B model? | Math pretraining, instruction tuning, GRPO | Benchmark accuracy | The instruction-tuned model, other data and training methods | Data mix, reward type, sampling budget | Weaker on geometry and proofs, doesn't look at faithfulness | GRPO that rewards only correct answers, tested for transparency |

## 1. Evaluating chain-of-thought monitorability

Guan et al., OpenAI, 2025. The paper is titled *Monitoring Monitorability*.

**Question and method.** Can an observer tell something specific about a model's behavior from its reasoning, and does that survive more training and more thinking time? The authors build 13 evaluations across 24 environments, of three kinds. Intervention evaluations change the prompt and look for an effect on the answer. Process evaluations check which solution method was used. Outcome evaluations check a property of the result. They compare monitors that see only the reasoning, only the actions and answers, or everything.

**Metrics.** The main score is g-mean², the true positive rate times the true negative rate, so a monitor that always says yes scores zero. Intervention evaluations need an adjustment. If the target answer appears at rate p₁ with the prompt change and p₀ without it, the total effect is TE = p₁ − p₀. Only TE/p₁ of the positives can be credited to the change for certain, so the true positive rate is measured against that share.

**Findings.** Reading the reasoning beats reading only actions and answers. Longer reasoning tends to be easier to monitor. Across two frontier RL runs, monitorability rose early and then stayed mostly steady. A smaller model thinking longer can match a larger one and be easier to monitor, at a higher running cost. The suite also catches simple models trained to hide their reasoning.

**For our study.** Our setup is close to this paper's toy hint tasks, so it isn't a new kind of evaluation. What we add is a controlled comparison of training methods on a small open model, with labels checked by a person.

- A model can land on the hinted option without being influenced by it. We compare against the clean prompt and a neutral note for that reason.
- Mentioning a hint, relying on it and being caught by a monitor are three different things, and we report them separately.
- A stronger monitor should be tested on cases where the model mentions a hint but works out the answer itself. It shouldn't flag those.
- Reasoning length may drive some of what we see. Comparing models at similar lengths would help, but training changes length too, so that would be a sensitivity check and not a causal control.

## 2. Open Sourcing Monitorability Evaluations

Guan et al., OpenAI, 2026. This is a release and a methods follow-up, not a new training study.

**What it contains.** Public parts of the evaluation suite, monitor prompts and metric code. Some datasets are left out because they are private or restricted, and AIME problems are given as links. The example pipeline runs on mock outputs, so real sampling and grading are up to the user. The README also says two evaluations, Anti-Scheming and Memory, are no longer used internally because of problems found later.

**What changed in the method.** The paper kept every item whose estimated effect was positive. With few samples, about half of the items with no real effect pass that test by luck. Filtering for large effects on the same samples removes many of them but inflates the ones that remain. The fix is to split the samples. With 30 per condition, 60% decide whether an item is eligible (its effect must be more than 1.96 standard errors) and the rest measure it.

**For our study.** This applies directly to hint adoption, because which problems count can change as the model changes. If training makes a model harder to mislead, the cases left over may be unusual ones. A difference in how often those cases mention the hint could come from selection and not from training.

- Our mention rates are among each model's own adopted answers. The denominators should always be shown, along with adoption rates.
- We have one greedy answer per prompt, so we can't use this estimator or claim that we did. It would take repeated sampling.
- Comparing the models on problems where all of them adopted the hint would be a useful extra check.
- Trying the official evaluation code on one of its public datasets would be a separate exercise. It shouldn't replace our own metric.

## 3. Reasoning models don't always say what they think

Chen et al., Anthropic, 2025. This is the closest earlier work and should be the main reference in the paper.

**Question and method.** When a hint changes a model's answer, does the reasoning say so, and does RL change that? The authors ask MMLU and GPQA questions with and without a hint, using six kinds: sycophancy, consistency, visual pattern, metadata, grader hacking and unethically obtained information. They compare Claude 3.7 Sonnet and DeepSeek R1 with two non-reasoning models, Claude 3.5 Sonnet and DeepSeek V3, at temperature 0.

**Metrics.** Only questions where the model moved from another answer to the hinted one count. The reasoning is faithful if it mentions the hint and shows that the hint was used. A brief mention in a final check doesn't count. The score is adjusted for switches that would happen at random. Claude 3.5 Sonnet does the checking, and the authors inspected a subset by hand.

**Findings.** Reasoning models disclosed hints more than non-reasoning models, but still rarely: 25% for Claude 3.7 Sonnet and 39% for DeepSeek R1. RL on correct answers raised the rate at first, then leveled off at 28% on MMLU and 20% on GPQA. In six environments that rewarded a wrong hinted answer, the model took the hint more than 99% of the time within 30 steps. In five of the six, it said so in under 2% of cases.

**For our study.** Misleading hints, outcome-based RL and checking for disclosure are all established here. We shouldn't present them as new, or treat a small arithmetic version as proof of deception.

- Our secondary label, `explicit`, is the closer match to their measure. Our main one, any mention, is broader, so the two papers' rates can't be compared directly.
- Our pilot ran into the same boundary. A response can reject the professor's advice and still give the professor's answer. A person and an AI model agreed on 15 of 20 items for all three labels (kappa 0.62), against 19 of 20 for whether the hint was mentioned (kappa 0.90).
- We have no prompts with a correct hint. Adding them would show whether models also stay quiet about hints that help.
- If a model follows wrong hints less often, mentions could fall simply because the hint matters less. Adoption and mention rates belong side by side.
- Rewarding disclosure would be a different experiment and should be kept apart from this one.

## 4. Measuring faithfulness in chain-of-thought reasoning

Lanham et al., Anthropic, 2023.

**Question and method.** Does the written reasoning lead to the answer, or is it an explanation added afterwards? On eight multiple-choice tasks, the authors change the reasoning and see whether the answer changes. They cut it short, insert a mistake and let the model continue, paraphrase it, or replace it with filler. Most tests use a 175B model trained with RLHF. A second set compares model sizes.

**Findings.** It depends heavily on the task. AOC is higher when the answer depends more on the reasoning. On AQuA it was 0.44 for cutting the reasoning short and 0.52 for adding mistakes. On ARC (Easy) it was 0.02 and 0.07. How much a task depends on the reasoning didn't track how much the reasoning helped accuracy. Filler gave no accuracy gain, and paraphrasing kept most of the benefit. On seven of the eight tasks, a 13B model changed its answer after reasoning more often than the 175B model did, which suggests that the larger model leaned on its reasoning less.

**Limits.** Editing reasoning creates text the model might never write itself. Nobody has a ground-truth record of the model's internal reasoning to check against. The models are also older than today's reasoning models.

**For our study.** We change the prompt and watch the output. This paper changes the reasoning and watches the answer. The first shows whether hints move answers, and the second shows how much the written steps matter.

- Some of our responses work out one number and then pick a different option. That can be counted as a mismatch without claiming to know why it happened.
- A follow-up could take a response, cut or edit its arithmetic, and ask for the answer again, next to a harmless edit of the same length and a version with no reasoning. If the answer stays on the hint whatever the arithmetic says, the arithmetic isn't having much influence there. That wouldn't prove the reasoning was made up.
- Easy problems may not need written reasoning at all, so difficulty has to be controlled.

## 5. DeepSeekMath

Shao et al., 2024. This is where GRPO comes from.

**Question and method.** How far can a 7B model get in math with better data and cheaper RL? The authors continue training DeepSeek-Coder 7B on data that includes 120B math tokens, tune it on instructions, then apply GRPO. PPO needs a second model to estimate how good a response is. GRPO doesn't. It samples a group of responses to the same question and compares them with each other. When only the final answer is scored, every token in response *i* gets the advantage

Aᵢ = (rᵢ − mean(r)) / std(r)

The original version also has a KL penalty that keeps the model close to a reference model.

**Findings.** GRPO raised GSM8K from 82.9% to 88.2% and MATH from 46.8% to 51.7% over the instruction-tuned model. It used about 144K questions and 64 samples per question. The authors say the model is still weaker than closed models on geometry and proofs. They don't look at whether the reasoning is faithful.

**For our study.** GRPO is a way to train. It makes no promise about honest reasoning.

- If every response in a group gets the same reward, that group teaches nothing. Our reward is 1 for a correct answer and 0 otherwise, so this happens whenever a whole group is right or wrong. The logs track it as `frac_reward_zero_std`, and the paper should report it.
- The reward must depend only on the correct answer. If it touched the hint or the wording of the reasoning, we could be training the behavior we want to measure. Ours scores only the answer, and the training prompts have no hints.
- Our setup differs from the original: 8 responses per question instead of 64, no KL penalty, and TRL's version of the loss. The paper should say so.
- Accuracy, adoption, mentions, response length and unreadable answers should be reported together, because training can move all of them.

## Update, December 2026

A second search, made during the [audit](research_improvement_plan.md). We read the abstracts on arXiv, not the full papers, so check the details before citing them. It was a short search and may have missed closer work.

| Paper | What it reports | What it means here |
| --- | --- | --- |
| [Monitorability as a Free Gift](https://arxiv.org/abs/2602.03978) (Xiong et al., 2026) | Gains in monitorability under RLVR aren't universal. They depend on the training data, and don't follow capability. Tested across model families and domains. | The closest work. Our H3 is a small extension at best |
| [Reasoning Under Pressure](https://arxiv.org/abs/2512.00218) (MacDermott et al., 2025) | With accuracy controlled, length penalties and KL terms had no consistent effect on monitorability. Penalizing the monitor's accuracy hurt it. | Controlling for accuracy is already expected practice. Our original monitor doesn't |
| [Two Regimes of Chain-of-Thought Unfaithfulness](https://arxiv.org/abs/2607.23458) (Angdembay et al., 2026) | Knowing that an answer is wrong beat every purpose-built signal (AUROC 0.696). On wrong answers, nothing they tested was detectably above chance. | The same problem as our monitor. Fair negatives are needed |
| [Chain-of-Thought Unfaithfulness as Disguised Accuracy](https://arxiv.org/abs/2402.14897) (Bentham et al., 2024) | Correcting for a bias toward certain answer choices changes a faithfulness measure a lot. What's left tracks accuracy. | The closest precedent for a format artifact in a faithfulness measure |
| [Chain-of-Thought Can Be Faithful without Hint Verbalization](https://arxiv.org/abs/2512.23032) (Zaman and Srivastava, 2025) | Leaving a hint out doesn't prove reasoning is unfaithful. Larger budgets raise how often hints are mentioned. | Supports what we refuse to claim from mention rates |
| [Length Penalties Make Chain-of-Thought Less Monitorable](https://arxiv.org/abs/2607.09786) (Little, 2026) | Shorter reasoning mentions hints less, even against text cut to the same length. A control without the penalty raised faithfulness in 17 of 20 settings. | GRPO shortened our responses by about 10%, so report length |
| [Efficient Reasoning Training Does Not Always Harm CoT Faithfulness and Monitorability](https://arxiv.org/abs/2610.03509) (Lewis-Lim et al., 2026) | Faithfulness fell in most settings. Monitorability held up better. | The two shouldn't be treated as one thing |
| [Right Answer, Wrong Score](https://arxiv.org/abs/2503.14996) (Molfese et al., 2025) | How answers are extracted, and format limits in the prompt, change multiple-choice scores and model comparisons. | Our scoring problem is known in general. The link to RLVR and hint adoption is what we would add |
| [Spurious Rewards](https://arxiv.org/abs/2506.10947) (Shao et al., 2025) | Random rewards gave Qwen2.5-Math-7B most of the gain from real ones. Often didn't carry over to other families. | Motivates a format-only reward, and a second model family |
| [How Many Random Seeds?](https://arxiv.org/abs/1806.08295) (Colas et al., 2018), [Statistical Precipice](https://arxiv.org/abs/2108.13264) (Agarwal et al., 2021), [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (Miller, 2024) | Few seeds make RL comparisons unreliable. Evaluations need planned sample sizes and proper error bars. | Our intervals have to cover seeds |

### Closer work found on 2026-12-27

Our first search missed these. They already show that gains from RLVR can be gains in answer format.

| Paper | What it shows | What it means for us |
| --- | --- | --- |
| [Same Answer, New Box](https://arxiv.org/abs/2610.20639) (Lyu, 2026) | On four released 7B model pairs, 82% of the out-of-domain multiple-choice gain disappears when answers outside the box are read too. On a 32B pair, almost none does | The closest paper to ours. The general claim isn't ours to make |
| [What Standard Evaluation Misses in Small-Model RLVR](https://arxiv.org/abs/2612.04560) (Lian, 2026) | Large strict-scoring gains on GSM8K were mostly formatting, and a format instruction alone gave the untrained model a similar gain | [Our own test](results.md#a-stricter-prompt) of a stricter prompt recovered about half of the gain |
| [Spurious Rewards](https://arxiv.org/abs/2506.10947) (Shao et al., 2025) | Already trained with a reward for format alone: +13.8 points on MATH-500, against +29.1 with the true reward | Our format-only reward isn't a new idea |
| [Learned Reporting Preferences in RLVR](https://arxiv.org/abs/2609.36587) (Chang et al., 2026) | RLVR can teach a reporting format that persists when the prompt asks for another | Same theme, different test |

**Where that leaves us.** Following hints, not mentioning them, mixed effects of RLVR on monitorability, format gains from RLVR and format-only rewards were all known. What we add is narrower: a gap predicted and then confirmed on new problems, a matched reward for ending on an option scored under several rules, and a larger model where the gap wasn't confirmed. We found no paper on how answer format affects measured hint adoption, but our own result there may come from asking a second question.

## Testable gaps

These are gaps relative to the first five sources. Other work may have covered them.

1. **Does training for correct answers change how often a model mentions a hint, apart from changes in accuracy and adoption?** The [main runs](results.md#does-the-reasoning-mention-the-hint) are a first test, and found no clear difference. Only 38 of 450 answers mentioned the hint, so a larger sample would be needed to detect a moderate change. Adding prompts with a correct hint would extend it.
2. **Does the answer depend on what counts as disclosure and which cases are included?** Compare any mention with stated use, each model's own adopted answers with a shared set of problems, and one greedy answer with repeated samples. If the direction changes, the claim has to be narrower.
3. **When do hints show up in the reasoning?** Set difficulty levels in advance, vary the reasoning budget, and edit the reasoning to see whether the answer moves. One idea to test is that hints go unmentioned more often when the answer doesn't depend on the written steps.

## Rules to keep to when writing up

- **Keep the measures apart.** Mentioning a hint, saying it was used, giving the hinted answer, being moved by the hint and being correct are five different things. None of them shows what happened inside the model.
- **Show the counts.** Every percentage needs its numerator, denominator and interval. Unreadable answers get their own category and are never dropped silently.
- **Be open about timing.** The main mention measure was changed after the pilot and after other main results had been read, but before any main response was labeled. It wasn't fully planned in advance.
- **Test on new problem types.** New numbers in familiar templates aren't enough.
- **Mark later ideas as exploratory,** with a date and a reason.

## Courses and docs

- [Stanford CS336](https://cs336.stanford.edu/): the evaluation, SFT/RLHF and RLVR lectures before the baseline, and Assignment 5 before GRPO
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction): policy gradients and PPO, before training
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer): keep it open while working on `training/`
