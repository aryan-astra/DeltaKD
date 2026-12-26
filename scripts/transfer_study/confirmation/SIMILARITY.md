# Robustness check for similar wording

The primary comparisons in PLAN.md use every selected example. This diagnostic was added after student predictions were cached and before any confirmation grades. The teacher was still collecting responses. It does not change the decision criteria, remove any primary records or select a classifier.

Compare each side of every new test pair with each side of the previous training, development and test release, the main and outside panels and the new training pool. Normalize case and Unicode, take ASCII letter and digit words, and form a set of consecutive two-word phrases. Flag a pair if the Jaccard similarity of either side with any reference reaches 0.8. Ignore empty sets. For each flagged side keep one witness and its source. This deterministic lexical check cannot identify all paraphrases, duplicate topics or examples in pretraining.

Report the retained class counts, equally weighted source and class accuracy, and the ten planned differences within this reduced set. Treat them as descriptive sensitivity estimates. No subgroup can rescue a failed primary comparison.
