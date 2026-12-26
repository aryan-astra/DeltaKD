# Recheck the ten planned comparisons

This small verification bundle answers a limited question. Do the recorded per-example outcomes yield the reported primary and secondary differences? The bundle excludes question text, answer keys, example IDs and model weights.

Upload DeltaKD-Check.zip to a new Google Colab CPU runtime and run the following in a cell. NumPy is the only nonstandard dependency. No models or teacher data need to be downloaded.

```python
!unzip -q DeltaKD-Check.zip -d /content/recheck
!OPENBLAS_NUM_THREADS=2 python /content/recheck/verify_effects.py
```

**correctness.npz** stores one bit for each individual decision, with a common shuffled order within each of the six 2,048-item strata. The arrays for small label budgets use axes for three budgets (16, 64 and 256 labeled training pairs per source), 32 paired fits and items. The adapter arms contain five fits. Fully supervised heads have one. **manifest.json** contains original array shapes, results, and file digests. Each estimate averages correctness across individual fits. No ensemble voting is used.

**verify_effects.py** implements an independent multinomial bootstrap with a different generator and random seed. Point estimates must agree to numerical precision. Interval endpoints vary slightly. The fixed interval resamples examples. The crossed interval also resamples complete matched training draws. The script checks both lower endpoints against the predeclared thresholds. The main comparisons use two-sided 95% intervals. The practical family uses two-sided 98.333% intervals for three questions, with both gold depths required for the first. **primary.csv** also includes nominal intervals.

**independent.csv** and **verification.json** are the recorded independent checks. The script rewrites these two files and produces independent_draws.npz in the extracted copy. This verifies the statistical calculation. Rebuilding the data and executing inference requires the full study materials.
