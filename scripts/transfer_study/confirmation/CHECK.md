# Independent check of the source-specific transfer study

Upload Check-Confirmation.zip to a fresh Colab CPU session. Use a notebook cell.

```python
!unzip -q Check-Confirmation.zip -d /content/deltakd_check
!OPENBLAS_NUM_THREADS=2 python /content/deltakd_check/verify.py
```

Only NumPy and the Python standard library are needed. The default runs 20,000 resamples. The script regenerates validation.csv, verification.json and independent_draws.npz in the extracted directory.

Each array in bits.npz stores individual correctness in the same shuffled order within each source and class, with axes for three budgets, 32 independent subset draws and binary-packed examples. The two training pools share a test set. The key does not expose text, labels or identifiers. spec.json pins the bitstream and the original point estimates and interval limits. planned.csv contains the graded comparisons.

The independent program compares both ends of both 97.5% intervals using a second random generator and multinomial resampling. Each estimate is in percentage points. A positive number favors the left-hand method, with the order reversed for Redis in the source-dependence test. Small interval differences are expected. If a decision differs, report that sensitivity. A statistical replay checks the calculation on saved predictions. It cannot establish the quality of the original labels or reproduce model inference.
