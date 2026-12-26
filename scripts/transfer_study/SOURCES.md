# Same-prompt source swap

This is a supplemental, exploratory mechanism check fixed while the main and choice grades are still closed. It does not change the model, development screen, original hypotheses, or decision thresholds in LOCK.md.

A student can learn from its own responses to two complementary instructions. This is a stronger control than using a reversed positive prompt as a proxy for a negative one. For each of the same 4,608 training pairs, obtain the same two instructions from the frozen student, 1.7B and 4B models. Use each one's own letter-free Yes and No readout. Use final-position taps 20, 25, 28 in the two 28-block models and 26, 32, 36 in the 4B model. The final tap includes the final normalization. Use the same train-only source and tap scaling for every model.

Cross which model supplies the score prior with which supplies the hidden target matrix. Run all nine combinations on the existing first-20-block student representation. Use exactly the same fitting rule, hyperparameters, 32 label draws, three training budgets, original orientation and evaluation examples as the primary model. Verify the two already implemented diagonal fits match numerical references. Keep the other seven fits as supplements. Make no choice based on these observations.

Report changes in mean accuracy at each size, overall and by domain. Include the differential from substituting the larger model's features while holding the source of scores constant, the reverse intervention, joint change, two main effects averaged over the other source, and the interaction. Use common paired 20,000-item-bootstrap replicates stratified by source and class, plus a crossed draw sensitivity. Report all endpoints as descriptive. The interaction can span two percentage-point scales. The intervention is on a fixed algorithm. It does not identify the effects of scale, architecture, tokenizer or corpus quality in isolation. Account for the two training instructions and the different compute demands. The 0.6B self condition shares parameters with the deployed model.

## Template check before grading

An input audit flagged a constant four-token difference. The original 0.6B and 1.7B templates finish with an empty thinking block when thinking is disabled. The native 4B Instruct 2507 template omits that cue. Check equality of all user instructions, exact token identity of the two smaller models, and the 4B token prefix after removing that constant suffix. Keep native templates. Treat the 4B result as a different model configuration. No predictions or selection rules changed.
