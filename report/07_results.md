## 7. Results

All numbers below are printed in the Results section of `banking77_routing.ipynb`, which
loads them from `results/phase4/` and `results/phase2/timing.csv`.

### Test scores

Every method was scored on the same 3,080 official test messages. Few-example scores are the
mean and sample standard deviation over the five fitting samples; full-data scores come from
one fit per method.

| Method | Few-example macro-F1 | Few-example accuracy | Full-data macro-F1 | Full-data accuracy |
|---|---|---|---|---|
| Majority class | 0.000 ± 0.000 | 0.013 ± 0.000 | 0.000 | 0.013 |
| TF-IDF + logistic regression | 0.675 ± 0.012 | 0.677 ± 0.012 | 0.892 | 0.891 |
| Embeddings + nearest neighbor, k=1 | 0.822 ± 0.009 | 0.824 ± 0.009 | 0.917 | 0.917 |
| Embeddings + weighted vote, validated k>1 | 0.811 ± 0.013 | 0.813 ± 0.013 | 0.917 | 0.918 |
| **Embeddings + logistic regression (selected)** | **0.851 ± 0.011** | **0.853 ± 0.010** | **0.926** | **0.926** |

The validated multi-neighbor setting is k=3 in the few-example condition and k=5 with full
data. The notebook's results table also has a `knn` row, the nearest-neighbor setting that
validation preferred (k=1 for few examples, k=5 for full data). It repeats one of the two
nearest-neighbor rows above in each condition, so it is not listed separately here.

The selected model, logistic regression on the frozen sentence embeddings, is the best method
in both conditions. With 10 examples per intent it scores 0.851 against 0.675 for TF-IDF
logistic regression. With the full training data both improve and the gap shrinks to 0.926
against 0.892, a difference of 3.4 percentage points. More labeled data helps the word-based
baseline far more than the embedding methods, which is the pattern we expected: pretrained
embeddings matter most when labels are scarce. The nearest-neighbor classifier we originally
proposed also beats TF-IDF in both conditions, but it trails logistic regression on the same
embeddings.

### Success targets

The proposal set two targets, and both were met.

- **Accuracy.** The mean few-example test macro-F1 should be at least 5 percentage points
  above TF-IDF logistic regression and above the majority baseline. The selected model is 17.7
  points above TF-IDF logistic regression and far above the majority baseline. The original
  nearest-neighbor method (k=1) also clears the target, at 0.822 against 0.675.
- **Speed.** Mean end-to-end inference should be under one second per message on a laptop. The
  slowest method averages 14.5 ms per message.

### Efficiency

| Condition | Method | Load (s) | Fit (s) | Mean latency (ms) | 95th pct. latency (ms) | Peak memory (MB) | Cost per 1,000 (USD) |
|---|---|---|---|---|---|---|---|
| Few-example | Majority class | 0.09 | 0.00 | 0.000 | 0.000 | 159 | 0.000000 |
| Few-example | TF-IDF + logistic regression | 0.09 | 0.43 | 0.312 | 0.521 | 264 | 0.000009 |
| Few-example | Embeddings + nearest neighbor | 7.75 | 1.27 | 14.486 | 16.799 | 705 | 0.000402 |
| Few-example | Embeddings + logistic regression | 8.10 | 1.48 | 14.106 | 17.319 | 715 | 0.000392 |
| Full data | Majority class | 0.09 | 0.00 | 0.000 | 0.000 | 159 | 0.000000 |
| Full data | TF-IDF + logistic regression | 0.10 | 7.50 | 0.396 | 0.752 | 639 | 0.000011 |
| Full data | Embeddings + nearest neighbor | 6.08 | 11.79 | 14.526 | 16.869 | 741 | 0.000403 |
| Full data | Embeddings + logistic regression | 5.81 | 13.67 | 14.324 | 16.487 | 742 | 0.000398 |

These were measured on one laptop (AMD Ryzen AI 7 350, 16 logical CPUs, Windows 11, CPU
inference, Python 3.14.7), one message at a time, on validation messages. The cost column
assumes $0.10 per machine-hour, which is our own round figure, and no method uses a paid API.
The majority baseline's latency is below the three decimals shown. Timings varied by up to
about two times between runs, so they are approximate.

The embedding methods spend almost all of their time encoding the message: about 14 ms
whichever classifier sits on top, and about the same with 770 or 7,982 fitting messages.
TF-IDF logistic regression answers in under half a millisecond and uses less memory, so it remains a
reasonable choice when plenty of labeled data is available and speed matters more than the
last few points of macro-F1. At the assumed rate, every method costs well under one cent per
1,000 messages.
