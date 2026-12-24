# DeltaKD selective alignment experiments

**Feature-Aligned Knowledge Distillation for Efficient Instruction-Tuned Large Language Models**

This directory contains runnable experiments and verification code. It extends the earlier order-transfer study. The research question is whether internal teacher features improve the smaller model beyond what it can learn from labels, its own signals or teacher answer scores.

## Recorded run

Use the private `artifacts/hybrid` folder. Open `results.png` for the comparison. The CSV files contain fractions, with the corresponding differences in fraction units. The archives are private because they include source text. Keep them outside Git. Unpack `reference.zip`, `adapters.zip` and `evidence.zip` together into a fresh Colab directory. Verify the manifests with `sha256sum -c` on the three files ending in `_checksums.txt`. The archive paths assume that the working directory contains these Python files and the `results` directory. Prefix tensors are temporary and can be regenerated from the locked model and IDs.

- [PLAN.md](PLAN.md) fixes the main experiment. Each question is asked separately with two opposite instructions. Success requires both first tokens correct. This is stricter than single-prompt accuracy. The two class counts are equal, so a shortcut that assumes the text always belongs to the first class and reverses its answer with the instruction scores 50% on this measure. An adapter scoring below 50% offers little operational value here. The unmodified model often repeats Yes.
- [LOW_LABEL.md](LOW_LABEL.md) defines a second experiment using both prompts to make one decision. All 256 items per task can inform feature alignment with 32 answer keys per task for the final readout. Twenty label subsets were used. Labels were used to balance the source populations. The independent transfer head in this experiment does not require either LoRA or a teacher at inference.
- [EXTERNAL.md](EXTERNAL.md) records the additional replication. Its frozen methods use training offsets only. The separately recentered results also use 128 distinct unlabeled target examples per source. The follow-up in `sensitivity.py` rescales the model inputs and selects regularization by leaving out one labeled item at a time. The two-way bootstrap resamples evaluation items by dataset and the 20 label draws. Both remain conditional on the same training corpus.

### What the comparisons establish

The selective method trained LoRA weights in the student but failed the predeclared superiority test. Selecting cases required scoring all 512 training pairs with the teacher. Just 86 pairs met the criterion. The study does not establish lower total training cost. The live one-word test also counted immediate termination separately. Periods after Yes or No fail that stricter check. One close first-token decision changed on re-batching the hybrid model.

The paired low-label method improved on the labels-only student on new data. It showed no reliable advantage over the simpler teacher response map. The student margin alone is also competitive in the replication. Substantial performance differences between sentiment and paraphrase tasks limit generalization. Scores describe custom English instruction pairs on filtered balanced samples, with unknown pretraining overlap. No TinkerBench agent, general instruction-following or leaderboard score follows.

There is a useful simplification. In the score-only variant the teacher provides one scalar difference. A linear reconstruction of this scalar followed by a linear readout without an extra intercept only rescales the reconstructed value. Any positive scaling gives the same binary answer at a zero threshold. All 40 fitted scales were positive. The independently fitted projection required no answer keys in its loss, and its predictions matched the score-only readouts on the replication. The label-balanced sampling and known direction of Yes still supply information.

## Run the exported models

On a Colab T4, populate the model cache with `python preload.py` for reproduction. For student-only deployment the smaller model is sufficient. These commands use only Qwen3-0.6B for prediction.

```bash
python live.py --prompt "Text: This movie was enjoyable. Is the sentiment positive? Reply with exactly one word, Yes or No."
python paired.py --review "The service was friendly and our food arrived quickly."
python paired.py --questions "How can I learn to swim?" "What is the best way to start swimming?"
```

`live.py` returns the first token from the hybrid adapter for seed 17. The main scores average three separately evaluated adapters. `paired.py` uses the two-prompt representation. It needs only `results/analysis/paired.npz`, the scripts and the cached student. Its two outputs correspond to the feature model from the first label draw and the teacher-response projection. The accuracy in the chart averages individual draws. These demonstrations are scoped to the two studied task families.

## Reproduce on a fresh Colab GPU

Use a new run directory with only the source files in it. Keep LF line endings. The recorded runtime used Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1 and peft 0.22.0. See `results/lock.json` for package versions. Models and data are revision-pinned. Run inside the source directory. The held-out forward passes cache features without inspecting accuracy. The lock precedes adapter training. Each mode uses the same training order within a seed.

```bash
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1
python preload.py
python items.py
python frozen.py train dev
python frozen.py test transfer
python smoke.py
python train.py --pilot
python freeze.py
python train.py
python evaluate.py
python metrics.py
sha256sum LOW_LABEL.md > lowplan.log
python low_label.py
python external.py
python replication.py
python sensitivity.py
python live.py
python paired.py --check
python verify.py
python plot.py
python pack.py models
python pack.py evidence
```

The live and training checks are GPU tests. The primary training code updates only Q and V adapters in blocks 24 through 27. `verify.py` checks the manifests, text separation, gates, sample order, finite losses, output IDs, saved readouts and score-reconstruction equivalence. Re-running on different hardware or different batch shapes can change near ties.

### Output guide

| Path under results | Contents |
|---|---|
| `inputs.json`, `sources.json`, `lock.json` | Data, source, model and environment records |
| `pilot/`, `fits/` | Development pilots, 24 PEFT adapters, batch orders, targets and losses |
| `outputs/` | Held-out token IDs, Yes/No scores and cached-tail checks |
| `analysis/metrics.csv`, `analysis/contrasts.csv` | Primary results, controls, task breakdowns and paired intervals |
| `analysis/live.json`, `analysis/timings.csv` | Warm forward passes on 256 paired items, exact-termination checks and batch sensitivity |
| `analysis/low_label*.csv` | Separate two-prompt experiment and supervision controls |
| `replication/`, `analysis/replication*.csv` | New inputs and results, including calibration-only samples |
| `analysis/sensitivity.csv` | Label-draw uncertainty and regularization sensitivity |
| `analysis/verified.json`, `analysis/paired_check.json` | Verification and standalone inference replay |

Public sources include [GLUE](https://huggingface.co/datasets/nyu-mll/glue), [PAWS](https://huggingface.co/datasets/google-research-datasets/paws), [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval), [Amazon English reviews](https://huggingface.co/datasets/mteb/amazon_reviews_multi) and [Yelp polarity](https://huggingface.co/datasets/fancyzhx/yelp_polarity). The paired prompts and scoring rules were created for DeltaKD.
