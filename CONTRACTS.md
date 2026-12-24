# Contract extraction under a small GPU budget

**Study scope.** This is an adaptation of the [public TinkerBench contract task](https://github.com/thinking-machines-lab/tinkerbench/tree/ecfd46f751729b53bcdff19cbdfd5e91e2526a2a/tasks/contract-clauses). Its original data builder and [passage scorer](https://github.com/thinking-machines-lab/tinkerbench/blob/ecfd46f751729b53bcdff19cbdfd5e91e2526a2a/tasks/contract-clauses/environment/workspace/clauses/score.py) were used on a Colab T4. The test and workspace scorer files matched byte for byte. Only raw extraction quality is compared. The official [benchmark](https://thinkingmachines.ai/news/tinkerbench/) evaluates an agent training a permitted model on Tinker, accounts for price and aggregates across multiple tasks. This study uses smaller Qwen3 checkpoints, a trained external retrieval stage and separate prompts. There is no official score or ranking.

## What was frozen

[CUAD v1](https://doi.org/10.5281/zenodo.4595826) was released by The Atticus Project under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream generator converts public contracts to sections and offsets. We further segment the text and select at most four sentences per section and clause type. Keep raw filings, labels, candidate text, model weights and per-item predictions outside version control. The public data may be in pretraining corpora. This is an extraction experiment only.

* The [builder](scripts/prepare_contract.py) pins the upstream commit, generator, scorer, CUAD archive and all three file hashes. The development flag excludes 29 of 393 contracts from fitting. Training uses 364 contracts and 96,049 text segments. Development has 372 requests. The disjoint grading set has 1,223 requests from 90 contracts.
* The [retriever](deltakd/contract_data.py) uses word unigrams and bigrams with TF–IDF and one linear SVM per type. Character overlap of at least 40% of a segment gives a positive example. Ambiguous overlaps are ignored. We mine difficult negatives by scoring each training document with a classifier trained on the other fold. The vocabulary is fit once on all training documents. Each of 2,429 pairs contains one positive and one hard negative of the same type.
* The [feature extractor](scripts/contract_features.py) takes the last prompt representation at index 21 of frozen Qwen3-0.6B and Qwen3-1.7B. The teacher and student produce Yes versus No margins for a candidate and definition. Trained classifiers add 65,665 deployed parameters each. Seeds 17, 42 and 73 use the [same loss and controls](POLICY.md) as the calendar study. Here the mismatch arm cycles across pairs, allowing the same type.
* The [development search](deltakd/contract_grade.py) uses one global cutoff per arm, shared over all its seeds. Standardize each score using development statistics. Blend each neural score at 25%, 50%, 75% or 100% with the retriever. The retrieval baseline uses zero neural weight. Try cutoffs from −1 to 3 in steps of 0.1. Select the highest mean development F1 and save weights, transforms, cutoffs and digests before reading any grading request in the prediction pipeline.
* After the initial development results, a [second comparison](deltakd/contract_residual.py) fits a linear head on differences between unit-normalized student features. Its target is the difference in teacher Yes/No margins after removing the linear contribution of the retriever gap and an intercept. We compare a constant positive ranking target, student residual and within-type shuffled teacher residual. Fit ridge regression with the average diagonal of the Gram matrix as penalty. Try weights of 10%, 25%, 50% and 75% with the same cutoff grid. This comparison was also locked before grading.
* Raw micro F1 combines the fraction of quoted words that matched labels with the fraction of annotated passages covered by at least half. Score each seed first, then average across seeds. For differences, resample whole contracts with all methods and seeds together, 10,000 times with seed 42. Intervals are descriptive, without a multiple-comparison correction.

## Reproduce in a clean GPU runtime

Use the environment in [the runbook](RUNBOOK.md) with the pinned models already cached. The observed Colab build used Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1, safetensors 0.8.0 and joblib 1.6.0. Only load retrieval artifacts built by your trusted run. Use a new output directory for each replication. Keep development locks intact. The official generator creates all partitions at build time. Checksum verification reads bytes of the grading partition. The training and development stages never consume its examples.

```sh
python -m scripts.prepare_contract
python -m deltakd.contract_data prepare
python -m scripts.contract_features train
python -m scripts.contract_features dev
python -m deltakd.contract_grade dev
python -m deltakd.contract_residual dev
python -m deltakd.contract_data test
python -m scripts.contract_features test
python -m deltakd.contract_grade test
python -m deltakd.contract_residual test
python -m scripts.contract_gate
python -m scripts.gate_report
python -m scripts.contract_demo --benchmark
python -m scripts.contract_demo
```

The last command runs a short fictional section. To supply a different section, pass `--section example.txt --clause "Governing Law"`. A trained model may return NONE or an incorrect quotation. Use the demo for research, with no automated legal decisions.

### Where to look

Under `artifacts/tinker/run/`, the two lock files are `lock.json` and `residual.json`. The aggregate outputs are `results.csv`, `contrasts.csv`, `residual_results.csv` and `residual_contrasts.csv`. Every score traces back to the candidate records, stored arrays and judgments. The [post hoc timing protocol](GATE.md) measures the model stage. The `fixed/` directory adds full-pipeline timings and all answer strings. That experiment uses the same grading set a second time and provides engineering evidence only.
