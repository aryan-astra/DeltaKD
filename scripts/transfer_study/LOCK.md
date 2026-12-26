# Locked questions for the new comparison

The study uses the release whose private panel manifest starts with `b8f6e4655fffa793`. Its answer file has been detached since sampling. This is an internal analysis plan, not a public preregistration. The earlier trial and the 768 development labels informed the design. Nothing here estimates the benefit of using only a handful of total labels from scratch.

## Models and selection

The **primary DeltaKD-20** is the frozen first 20 blocks of Qwen3-0.6B with a learned linear readout of the last token at blocks 14 and 20. Fit one shared vector using Qwen3-1.7B only in training. Normalize by source from training in both orders with pooled fallback for every new source. Always keep one positive question in the deployed pass.

Learn a ridge map from the student to the paired teacher means from blocks 20, 25 and normalized 28. Use both orders with half weight per view and ridge 0.05. Equalize each source and tap's teacher feature energy. Learn which directions in the student can predict these teacher features. Give those directions greater flexibility when fitting the labels. The hidden term has weight 10, ridge 2 and teacher-score prior 0.25. This is the best mean development recipe among the screened three-budget hidden variants at block 20. The teacher is never called by the shipped student. The 4B alternative, curated NLI baseline, deeper and full-supervision heads are secondary.

The comparison uses the same 4,608 paired training examples everywhere. All 9,216 teacher prompts are available for transfer, including the pairs whose gold labels are hidden. Each of 32 new draws (61002–61033) independently permutes the six source-by-label cells and takes nested prefixes. All arms share these labels. Use 16, 64 and 256 training labels per source. Average the correctness of individual fits. Never vote across draws for a headline result. The 8 pilot draws from the same pool were for development. The stratification assumes access to a labeled pool. Development labels are extra, and may influence the choice across budgets.

## Primary claim

Quantify added value of aligned representations by taking the mean accuracy difference in percentage points on the 12,288 independent main pairs. Weight the three budgets, 32 paired draws, three sources and binary classes equally. Require the lower two-sided 95% percentile endpoints to exceed zero against **all** of the following.

- The strongest tuned 20-block score method, using the standardized difference and sum of the teacher's two margins. Alignment ridge 0.05, score weight 10, ridge 0.5 and prior 1.5. The score search includes single margins, their joint signal and nonlinear transformations. The matched version fixes ridge 2 and prior 0.25 as in DeltaKD.
- The mean of three conditional pairing controls with seeds 3301, 7601 and 12101. Each keeps source, both teacher-margin associations, softened contrast, log length associations and per-source covariance. This control tests pairing beyond a specified *linear* nuisance span. It does not prove conditional independence.
- Both the development-selected 20-block gold readout (pooled original, ridge 0.1) and the 20-block gold readout with the same training normalization as DeltaKD (original orientation, ridge 0.5).

For a stronger interpretation specific to the larger teacher, also require improvement over a head borrowing the reversed student's deeper features while keeping the identical 1.7B score prior. This is one conjunctive research question. If any required comparison fails, do not claim a general advantage for hidden transfer. The alternative score-free, self, margin-only and larger-teacher comparisons are diagnostics.

## Practical secondary questions

- Is 64-label-per-source DeltaKD-20 within **one percentage point** of two-order gold-only learning with 256 per source at 20 and 28 blocks? Use the best development 256-label gold versions, pooled strong order ridge 0.025 and group strong order ridge 0.1. Include both 16 and 256 for context. Compare each to itself at 64 as well. The threshold is an engineering tolerance for comparable decisions, equivalent to at most 10 extra errors per 1,000. No generally accepted margin or cost equivalence is assumed.
- Is the 25-block pooled, strongly order-regularized, full-label head within the same tolerance of its identically fitted 28-block version (ridge 0.025 in both)? Measure real speed. Give the same 25-block probe to each paired adapter too. Check the earlier 28-block comparison, the effect of reordering, original one-order gold, ordinary augmentation, a matched wrong pairing and the full hidden-transfer variant.
- Does the previously selected feature adapter improve accuracy over the corresponding score adapter across the five seeds? Also compare the original and common label-trained readouts. Use raw logits for the original comparison. The calibration sensitivity analysis subtracts the training-only mean by source, with one global fallback.

For these three secondary questions control the family using two-sided 98.333% intervals (Bonferroni), plus nominal 95% for readability. For the first two require the adjusted lower endpoint above −1. For the third require it above zero. Treat all other individual comparisons as exploratory, including the larger teacher, transfer to the four outside sources, single-source details, individual budgets and apparent wins.

## Uncertainty and integrity

Compute 20,000 paired stratified bootstrap resamples of independent main pairs. Include separate 20,000-draw sensitivity intervals resampling the paired fits as well as items. Use the same draw index across sources and budgets. For the primary and practical comparisons require both the fixed-fit and crossed intervals to pass. These describe a fixed pool, tuning set and selection procedure. They cannot model new corpora, labelers, model families or the uncertainty of development screening. Five adapter seeds give limited resolution.

Report natural prevalence, balanced accuracy, class recalls, false accepts and misses, precision, positive F1 and AUROC. External descriptive intervals resample shared components, merging tweet components by topic. For MQP keep paired rewrites together. Report ranking and both-correct. Keep official evaluation-origin rows separate from PAWS training-origin holdouts. Include all cases at the fixed zero threshold with ties negative, and give the missing-computation reason for any failed reference. Control logit sign flips on replay. Save model selections, weights, code, prompts, all decision scores and their digests independently from the grading step.
