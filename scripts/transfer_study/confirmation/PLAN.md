# Independent check of source-specific transfer

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

This is an internal confirmation protocol. It was written **after** inspecting the 12,288-pair study. That panel is now development evidence for this question. It cannot supply evidence that the new rule works. Do not combine it with the replication for a headline score. All fresh examples and the answer key must be separated before prediction. No threshold, method, or model can be selected from fresh results.

## Question

The existing study suggests that matching the teacher's hidden features can help more on QQP than on Redis. It also suggests that the teacher's own two-prompt decisions are much more reliable on Redis. Can a small model exploit this difference using only the subset of labels available during training?

## Rule

Use one Qwen3-1.7B teacher, two instructions for each of the 4,608 training pairs, and the same 20-block Qwen3-0.6B student as in the main study. Reuse the exact hidden-alignment head H and tuned score head S. Neither sees any new class labels outside its assigned subset. Subtract the mean teacher score contrast in each training source. Determine how often its sign matches the selected training answers.

For a source with k correct out of n, form a Beta(k+1, n−k+1) distribution. For each of the three sources compute the probability q that its draw exceeds both other draws under independence. This smooths a rank, avoiding an arbitrary cutoff and brittle ties. The q values sum to one. This is a modeling heuristic. The examples were drawn from balanced pools, so the numbers are not calibrated probabilities of the best real-world policy.

Scale the two heads separately to root-mean-square margin one on all original-order training inputs of the relevant source. Combine (1−q)H + qS into one linear readout for that source. For an unknown source use pooled normalization with q = 1/3. Use the same sign rule, one student pass and no teacher at inference. The rule assumes one source is relatively well served by teacher scores. It cannot decide whether all sources favor the same method.

## Controls

- H, S and the identical-hyperparameter score-only head M.
- Constant blends with 1/3 and 1/2 weight on S. The 1/3 control uses the same average weight as the training rule.
- An adaptive score-only control replacing H with M, using the same q. A fixed rule uses S for Redis and H elsewhere, chosen from previous results. Two cyclic rotations assign each q to the wrong source. A hard version always uses S on the source with the most correct teacher decisions, sharing that weight evenly on a tie.
- Hidden-only transfer, labels alone, the standard teacher and the teacher calibrated with the same labels. The labels-only comparator at 256 per source uses the single-order 20-block configuration that was strongest among the four existing gold controls in the previous follow-up.

## Why compare these methods?

[Confidence-aware multi-teacher distillation](https://arxiv.org/abs/2201.00007) uses training answers to estimate reliability for each example. [Adaptive mutual distillation](https://arxiv.org/abs/2610.02856) adjusts transfer across tasks with validation feedback. [A controlled comparison during pretraining](https://arxiv.org/abs/2605.11513) reports how tuning the logit control affects apparent benefits. These motivate a narrower question in supervised classification. We mix two learning signals from the **same** teacher, using no extra validation pass or teacher calls to compute the weights. Any uniqueness claim about the general idea of adaptive distillation would be too strong.

## Sampling and implementation

Use the previously archived component graph. Exclude every component represented in historical data or the entire 17,806-pair study. Use only unused components in the public **training** tables for this separate custom holdout. It is neither an official test split nor evidence against model pretraining contamination. Reject cross-source components in the remaining candidate file, normalized-identical endpoints, short texts, control markup and prompts exceeding 160 tokens. Apply the same tokenizer and length tests as the original release. Use a fixed permutation with seed 875219, one qualifying row per component. Stop drawing a cell once filled. Preserve offsets, exclusions, class counts and component IDs.

Set aside one new training pool of 768 items per source and class, for 4,608 pairs in total. Request a further 8,192 per class in QQP and Redis and 1,024 per class in PAWS, where fewer independent groups remain. If necessary reduce both classes of that source to the largest available multiple of 32 after reserving the training pool. Require at least 512 per class. Randomize the panel order and detach labels. An audit must confirm the selected rows against the original raw data after prediction.

Measure performance twice on the **same** new pairs, first with the original training pool and again with the disjoint fresh training pool. The second is the stricter replication. The fixed sample sizes are 16, 64 and 256 per source. Use 32 nested, balanced draws as before. Use seeds 61002–61033 for the original pool and 71002–71033 on the new one. All training signals, scaling and reliability weights are specific to their respective training pool. Do not use the previous results to set any weight in the adaptive rule. Verify the independent implementation against existing stored head coefficients before grading. Export the first preassigned 64-label fit of each pool regardless of performance.

## Decisions

For each pool, report mean accuracy across the three budgets, 32 individual fits, three sources and two classes with equal weight on each axis. Item counts vary, so raw per-item accuracy and this macro average can differ. Use 20,000 paired bootstrap replicates stratified by label and source, then a crossed version also resampling matched draw indices. Use common draws for all comparisons within a pool. Resampling is conditional on a training pool. Two pools cannot establish general robustness to training data.

Two questions share the error budget. Use two-sided 97.5% intervals in each question. In every required contrast require **both** lower endpoints above zero, in **both** pools. These are conjunctions. Failing any component means the corresponding broad claim fails. Treat individual methods, budgets, simple majority-of-wins counts, absolute teacher differences and deployment checks as descriptive. Alternative analyses cannot change these decisions.

1. **Source dependence.** Against both S and M, H must win on QQP and lose on Redis, averaged over label budgets. Also show the difference between sources and PAWS separately.
2. **Adaptive improvement.** Over the full three-source macro average, the adaptive rule must beat H, S, M, both fixed blends and the adaptive score-only control. The fixed dataset lookup is an explicit separate diagnostic. Do not describe the adaptive method as better than this lookup unless supported separately.

Use the teacher without labels and with the same labels as contextual references. Report the accuracy of the one exported fit separately. Run all language-model computation in Colab. Freeze all new examples, weights, raw prediction files, implementation files and analysis plan before loading the key. Never change the original prediction lock or mix these outcomes with the original study or the choice branch.
