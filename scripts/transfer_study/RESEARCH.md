# Research basis and scope

**Study question.** When training labels are scarce, does a larger model's internal representation improve a short, single-pass student beyond its answer scores, its own activations and the geometry of the learning problem?

This is a targeted literature and implementation review. Protocol choices were informed by the papers below, official model cards and public implementations. Community discussions suggested possible failure modes. They furnish no numerical evidence for this study. None of the cited work validates DeltaKD's measured effects.

## What is already established

| Prior work | Design consequence |
| --- | --- |
| [Learning with privileged information revisited](https://arxiv.org/abs/2408.14319) examines experimental confounds when a richer training view is available. [Deconfounded representation similarity](https://arxiv.org/abs/2202.00095) studies input structure as a source of misleading similarity. | Hold the classifier and labels fixed. Challenge both the original pairing and the post-projection similarity structure. |
| [Feature structure distillation with centered kernel alignment](https://arxiv.org/abs/2204.08922) transfers relations between feature representations. [Linear projections for few-class distillation](https://arxiv.org/abs/2409.20449) explores information beyond a short class distribution. | Test a binary problem where very little information fits into a single margin. Use both teacher margins and nonlinear alternatives during development. |
| [Task-specific intermediate probes](https://arxiv.org/abs/2603.12270) study the difference between teacher outputs and signals available internally. [SPIN](https://aclanthology.org/2024.findings-acl.277/) uses intermediate neurons in LLM classification. | Read multiple blocks. Distinguish the readout from the inference backbone and actually remove unused later blocks. |
| [Semiparametric distillation](https://arxiv.org/abs/2104.09732) analyzes when the teacher signal can introduce bias. [MultiBERTs](https://arxiv.org/abs/2106.16163) accounts for both example and model variation. | Pair all draws. Include a second bootstrap over training draws. It is still conditional on one initial pool, model family and development process. |
| [Consistency for symmetric classification](https://aclanthology.org/2022.findings-acl.148/) studies order dependence. [PARAPHRASUS](https://aclanthology.org/2025.coling-main.585/) and [task-oriented paraphrase analysis](https://arxiv.org/abs/2403.17564) document differences across paraphrase settings. | Test the same pair in reverse. Keep individual source metrics and score outside sources separately. Include [ordering of similar questions](https://aclanthology.org/2023.starsem-1.24/) as a distinct evaluation. |
| [Choice order sensitivity](https://aclanthology.org/2024.findings-naacl.130/), [multiple-choice selection bias](https://arxiv.org/abs/2309.03882) and [permutation debiasing with a teacher](https://aclanthology.org/2024.findings-acl.81/) motivate a related check. [Few-shot MCQA distillation](https://aclanthology.org/2025.findings-emnlp.452/) also studies low-data settings. | Evaluate at three answer counts. Change which letter refers to each option. Count stability by answer identity, including wrong answers that stay wrong. |
| [Calibrate Before Use](https://proceedings.mlr.press/v139/zhao21c.html) and [Batch Calibration](https://arxiv.org/abs/2309.17249) predate this work. | Report the frozen student's uncorrected and centered scores. Estimate offsets on the training pool only. A large gain from centering is a baseline observation. |
| [AnyJev’s public implementation](https://github.com/indoos/anyjev/blob/main/bench/distill_heads.py) illustrates closed-form head training. [Operational gaps in semantic caching](https://arxiv.org/abs/2606.19719) highlight the difference between ranking and actual decisions. | Compare readouts at the same threshold and keep misses and false matches separate. No cache or clinical safety claim follows. |

## Candidate contribution

The specific test combines a score prior, a training-only hidden-feature map and a small supervised correction that folds into one early-exit readout. The controlled source swaps keep the user instructions fixed. The paired controls distinguish three operations that can otherwise be conflated.

1. Change which teacher feature belongs to a training example while retaining specified linear associations in teacher space.
2. Rotate the transferred features while retaining their second moments on the deployed training inputs. A stricter version also retains their associations with the score information.
3. Independently change the model supplying the hidden map and the model supplying the score prior.

These controls are a concrete experimental contribution. The underlying ideas of learning with privileged information, probing, ridge regression, order consistency and calibration have substantial prior work. This review does not establish global novelty, priority or state-of-the-art performance. The projected-spectrum analysis was added after a training-only dimensionality audit. The [plan](SPECTRUM.md) records its exploratory status.

## How to interpret fewer false matches

This section was added after the class-specific follow-up. The result concerns a labeled question-pair task at a fixed decision threshold. Three comparisons put that result in context.

- [Trans-Encoder](https://arxiv.org/abs/2109.13059) studied joint learning between bi-encoders and cross-encoders for sentence pairs. Pairwise distillation already has a literature. Our test uses a single frozen, shortened decoder student with different training signals and identical inference inputs.
- [Pointwise Paraphrase Appraisal is Potentially Problematic](https://arxiv.org/abs/2005.11996) shows why pair accuracy alone can miss failures in use. We separate false matches from missed duplicates, inspect ranking and compare a single exported model with the average procedure. A real retrieval or answer-reuse system would require a separate evaluation of full candidate lists, changed duplicate rates and costs of mistakes.
- [A Study on Hidden Layer Distillation for Large Language Model Pre-Training](https://arxiv.org/abs/2605.11513) compares hidden and score transfer in another setting and finds inconsistent advantages. [Linear Projections of Teacher Embeddings for Few-Class Distillation](https://arxiv.org/abs/2409.20449) directly studies the limitations of a small answer space. A short answer space is a reason to test hidden transfer. It does not guarantee that hidden transfer will win.

The narrower finding is a measured decrease in false matches against two score controls on both of our QQP samples, alongside a failed attempt to route the learning signal by teacher accuracy. The [class comparisons](lab/CLASSES.md) are exploratory. To establish this error pattern as a new primary result would require an independent, predeclared study with more question sources and an explicit acceptable loss in duplicate recall. The current data do not prove the absence of that loss.

## Checkpoints and data

The main student is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B). The main teacher is [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B). The alternative [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) uses a different native assistant cue. It is a model replacement, so a comparison cannot isolate parameter count. The [DeBERTa NLI reference](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) sees both entailment directions. Its logistic classifier uses all available training labels. It is an external quality reference with different supervision and prediction cost.

- Main sources are [GLUE QQP](https://huggingface.co/datasets/nyu-mll/glue/viewer/qqp), [PAWS](https://github.com/google-research-datasets/paws) and [Redis LLM paraphrases](https://huggingface.co/datasets/redis/llm-paraphrases). Redis contains synthetic examples. The project controls overlap with known earlier rows using connected text components across accessed tables. The custom mix includes unused PAWS training rows. A public validation or test designation alone cannot rule out base-model exposure.
- External checks use [MQP](https://github.com/curai/medical-question-pair-dataset), [STS-H](https://huggingface.co/datasets/impresso-project/sts-h-paraphrase-detection), [SemEval PIT](https://github.com/cocoxu/SemEval-PIT2015) and [Opusparcus](https://gem-benchmark.com/data_cards/opusparcus). English dialogue and tweets use binary conversions of graded judgments, excluding ambiguous cases. For MQP both rewrites are kept with each anchor. These are judgments of similar intent.
- The separate choice extension uses [QASC](https://arxiv.org/abs/1910.11473), [CommonsenseQA](https://aclanthology.org/N19-1421/) and [Social IQa](https://aclanthology.org/D19-1454/). These original dataset references identify provenance. Retrieved facts are excluded. The reported numbers apply to our filtered, reordered evaluation.
- The lab’s [TinkerBench protocol](https://thinkingmachines.ai/news/tinkerbench/) evaluates agents that carry out an end-to-end training job under specific resource limits and a hidden evaluation. A student classifier's accuracy cannot be placed on that leaderboard.

Model revisions, data digests and exclusions are in the pinned study manifests. Protocol and model details are in [DESIGN.md](DESIGN.md), [LOCK.md](LOCK.md), [METHOD.md](METHOD.md) and the [choice extension](choice/PLAN.md). The public code omits downloaded examples, local model assets and private archives.
