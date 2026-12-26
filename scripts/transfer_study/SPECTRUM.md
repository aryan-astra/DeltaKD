# Projected-spectrum control

**Exploratory, fixed before the paraphrase scores are opened.** This check follows the geometry audit of training features. The multiple-choice results are already known. It cannot rescue a failed primary comparison and it does not change the plan in LOCK.md.

## Problem

The original conditional shuffle preserves covariance and a set of nuisance associations *before* learning the alignment map. After projection, the feature matrix on averaged training inputs has effective dimension about 7.82 for the real 1.7B teacher and 3.31–3.35 for the three controls. A gain could partly reflect the amount of regularization applied to the student. Preserve the geometry **after** projection on the actual single-order training matrix used for the supervised correction.

## Intervention

Write the thin singular system of the 4,608 by 2,048 standardized training matrix as X = U S Vᵀ. Let B be the actual normalized projected coefficient matrix and E = X B. Within consecutive blocks of at most 64 singular directions use an independent orthogonal rotation R. Group nearby singular values, keeping the largest to smallest ratio at most two per block. Leave numerically singular directions fixed. Replace B with V S⁻¹ R S Vᵀ B. The projected feature Gram matrix Eᵀ E and the nonzero eigenvalues of E Eᵀ are unchanged. The labeled subset's Gram matrix can change. Keep the original score prior and all regularization parameters.

Run three fixed rotations (seeds 18803, 27109, 42251) and three restrained rotations with the same seeds. In the second set fix the projection into each block of these nuisance vectors on the training rows — a per-source intercept, both teacher margins, the softened target, log token length, plus the projected score directions and prior. Thus Cᵀ E is preserved for those vectors C. Use no gold labels to construct rotations. Check orthogonality, covariance preservation, the singular-value spread, nuisance preservation and the relative change to the actual example similarities. No inference-time cost changes.

Use the original nested 32 draws, all three budgets and first order. Compare the real map with the mean accuracy of the three rotations for each family with paired 95% intervals and the same crossed-draw sensitivity. Report all rotations and their differences. The rotations are diagnostic counterfactuals. They do not constitute an exchangeable permutation test or identify a causal mechanism. Restricting the rotation may leave important structure in place. Coefficient norms and transferred geometry on unseen examples may change.
