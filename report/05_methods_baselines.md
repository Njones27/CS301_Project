## 5. Methods

### 5.1 Baselines

All values below are printed in the Methods section of `banking77_routing.ipynb` and saved in
`results/phase2/`.

Every method, baselines included, follows the same contract: `fit(texts, labels)` learns from
a fitting set, and `predict(texts)` returns one intent name per message. Both baselines are run
in both conditions: the full-data condition fits on the 7,982 training messages, and the
few-example condition fits on each of the five 770-message samples (seeds 0 to 4).

#### Majority class

The majority baseline predicts the most frequent intent in its fitting set for every message.
In the few-example samples every intent has exactly 10 messages, so all 77 counts tie. Ties go
to the alphabetically first intent, ignoring case: BANKING77 has one capitalized intent,
`Refund_not_showing_up`, which plain string order would put ahead of every lowercase intent.
With this rule the few-example baseline always predicts `activate_my_card`, and the full-data
baseline predicts `card_payment_fee_charged`, the largest intent (150 messages). The
nearest-neighbor vote in section 5.2 breaks its ties in plain string order instead; both rules
were fixed in advance.

#### TF-IDF with logistic regression

Each message is represented by TF-IDF weights over word unigrams and bigrams
(`TfidfVectorizer(ngram_range=(1, 2))`, other settings at scikit-learn's defaults). The
vectorizer's vocabulary and IDF weights are learned inside `fit`, from the fitting set only, so
no validation or test text shapes the features. A multinomial logistic regression with an L2
penalty (`LogisticRegression(C, max_iter=5000)`, lbfgs solver) is trained on these features.
No run produced a convergence warning.

#### Choosing C on the validation set

The regularization strength C was chosen from the fixed grid {0.01, 0.1, 1, 10, 100, 1000} by
validation macro-F1 over all 77 intents (`f1_score(..., labels=splits.labels,
average="macro", zero_division=0)`), the same objective used for the proposed approach. C was chosen separately
for each condition. In the few-example condition, each C is scored by its mean over the five
seeds, and one C is used for all five, rather than a different C per seed. An exact tie would
go to the smaller C. The test set was never used.

| C | Few-example (mean of 5 seeds) | Full data |
|---|---|---|
| 0.01 | 0.5818 | 0.0604 |
| 0.1 | 0.5902 | 0.6037 |
| 1 | 0.6053 | 0.8268 |
| 10 | **0.6431** | 0.8692 |
| 100 | 0.6429 | **0.8706** |
| 1000 | 0.6337 | 0.8610 |

The chosen values are C = 10 for the few-example condition and C = 100 for full data. Neither
lies at the edge of the grid. In the few-example condition C = 10 and C = 100 score 0.6431
and 0.6429, so the choice there is effectively a tie. At the chosen settings, validation macro-F1
is 0.6431 (sample SD 0.0118 over the five seeds) few-example and 0.8706 full data, while the
majority baseline scores 0.0004 and 0.0005. These are selection scores, slightly
optimistic because C was chosen on the same validation set; the single test evaluation in
section 7 gives the unbiased numbers. The choices are frozen in `results/phase2/selection.json`,
which the test evaluation loads with `routing.baselines.load_selection()`.

#### Measuring efficiency

`routing/timing.py` measures every method the same way, baselines and embedding methods alike:

- **Model-loading time:** constructing the model, which is where pretrained weights such as
  a sentence encoder are loaded.
- **Fit time:** one `fit` call on the whole fitting set (for the embedding methods, encoding
  and indexing the labeled messages).
- **Latency per message:** `predict` on one message at a time, as a router sees traffic.
  Twenty warm-up calls are not counted; we report the mean and the 95th percentile over the
  next 300 calls. All messages come from a fixed random sample of the validation set.
- **Peak memory:** the highest resident memory of the process, and how much it rose above the
  level before the model was loaded. Each method is measured in its own fresh process, so the
  number is not inflated by earlier work. For full-data TF-IDF this peak is reached while
  fitting (the solver), not while routing messages.
- **Cost per 1,000 messages:** mean latency × 1,000 messages, priced at an hourly hardware rate.
  We assumed $0.10 per machine-hour; this is a round figure of our own for a small CPU machine,
  not a quoted price, and the cost scales in proportion to it. This assumes the machine handles messages one after
  another and does nothing else. No method uses a paid API.

The embedding routers are timed through `routing.timing:timing_router`, which turns the embedding
cache off and loads the encoder in the constructor, so loading is not counted as fit time and
every prediction includes encoding. Few-example timings use seed 0, since the five samples have
the same size. Results for every method are saved to `results/phase2/timing.csv`
and reported in section 7. They were measured on one team member's laptop (AMD Ryzen AI 7 350,
16 logical CPUs, Windows 11, CPU inference) under Python 3.14.7, which is newer than the
Python 3.12 environment pinned in `requirements.txt`.
Timings vary by up to about 2× between runs on the same machine, so they are given as
approximate.
