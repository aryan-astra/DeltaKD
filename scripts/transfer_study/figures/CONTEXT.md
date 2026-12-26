# Follow-up checks on the final run

These checks were designed **after** the main results were available. They are exploratory. No student, prompt, threshold, primary interval, hyperparameter or chosen checkpoint changes. No benchmark language model runs again. The input primary manifest begins with `684f7fe1e03da96f`.

## Is the teacher comparison fair?

The standard teacher reference uses training offsets without labels. The second reference calibrates on all 4,608 labels. Neither has the student's label budget. Refit just the existing logistic readouts at each of the 96 preassigned subsets, on the same cached responses used in the locked study. For the 1.7B and 4B models, fit an intercept and weights for the two teacher margins in each domain and a pooled fallback. For DeBERTa, retain the single four-variable readout based on both directions. Keep training-only centering and scaling on all unlabeled training items, C = 1, no added tuning and zero as the decision boundary. Reconstruct the full-label references first and compare them numerically. Score the existing student against each version.

This equalizes which labels a readout receives. The student still uses one prompt with a shortened backbone and the teacher uses two. Models, pretraining, supervised histories, tuning effort and inference costs differ.

## What changes with source and labels?

Use the already fixed outputs to report the full grid for three sources, three budgets and both the tuned and matched score controls. Include the mean over budgets by source, differences between each source pair, leave-one-source-out averages, and the change from 16 to 256 labels. Report a hidden-only analysis using the previously stored readout with zero direct score prior, as well as the gold-only, score-only and residual comparisons. Include the strongest single-order gold systems and the effect of discarding PAWS training-origin holdouts. The uneven public-origin subset measures accuracy under its observed mix.

Use paired bootstrap draws by item within each source and class and by training subset, shared across all contrasts. Alongside pointwise 95% intervals, show a simultaneous interval using the 95th percentile of the maximum absolute centered, standard-error-scaled bootstrap deviation across the **whole reported follow-up grid**. No part of this adjustment makes a post hoc family prospective. Use the original results for the planned decisions.

## Practical speed

Time already selected model paths on the same 768 development inputs with one sentence pair and batches of 32. Both inputs for a two-view model are processed in a single batch. Use randomized order and warm the models. Exclude tokenization, download and model loading. Use the full-label logistic coefficients when timing a reference. Coefficient values do not change the number of operations. This hardware-specific check has a separate time window from the three-depth comparison and does not reuse any test prompts.
