## 8. Ablation study

All numbers and the figure below appear in the Ablation study section of
`banking77_routing.ipynb`.

### What is changed

The selected approach has two parts: the frozen sentence encoder that turns a message into a
vector, and the classifier on top of those vectors. Each row below replaces one part and keeps
everything else the same: the same fitting messages, the same five few-example seeds, the same
test set, and the same metric.

- **Classifier replaced by nearest neighbor, k=1.** The message takes the label of its single
  closest fitting example. This is the proposal's ablation: no voting.
- **Classifier replaced by the weighted vote.** The proposal's original method: a
  similarity-weighted vote over the validated number of neighbors (k=3 few-example, k=5 full
  data).
- **Embeddings replaced by TF-IDF.** Logistic regression is kept, but on word unigram and
  bigram features instead of sentence embeddings.

### Test results

| Version | Few-example macro-F1 | Change | Full-data macro-F1 | Change |
|---|---|---|---|---|
| Selected: embeddings + logistic regression | 0.851 ± 0.011 | | 0.926 | |
| Classifier → nearest neighbor, k=1 | 0.822 ± 0.009 | -2.9 | 0.917 | -0.9 |
| Classifier → weighted vote, validated k>1 | 0.811 ± 0.013 | -4.1 | 0.917 | -0.8 |
| Embeddings → TF-IDF | 0.675 ± 0.012 | -17.7 | 0.892 | -3.4 |

Few-example values are the mean ± sample standard deviation over five seeds. Changes are in
macro-F1 percentage points against the selected approach.

**The sentence embeddings matter most.** Replacing them with TF-IDF costs 17.7 points with 10
examples per intent and 3.4 points with the full training data. The choice of classifier on
top of the embeddings matters much less: at most 4.1 points in the few-example condition and
under one point with full data.

**Voting did not help with few examples.** The proposal asked whether a vote across several
neighbors beats the single closest example. On the test set the vote was lower than k=1 in all
five few-example runs, by between 0.1 and 2.1 points, and it averaged 0.811 against 0.822.
With the full training data the vote was 0.1 points higher. With only 10 examples per intent,
the second and third nearest neighbors often belong to a neighboring intent, so they add
noise rather than evidence; with 28 to 150 examples per intent there are enough same-intent
neighbors for the vote to be harmless. The scores are consistent with this explanation but do
not prove it.

### The same comparison on validation

The neighbor settings were chosen on the validation set before the test run, and the paired
comparison there shows the same pattern.

| Condition | Validated multi k | k=1 macro-F1 | Multi macro-F1 | Delta (F1 points) | Runs |
| --- | --- | --- | --- | --- | --- |
| fewshot | 3 | 0.809986 +/- 0.006013 | 0.799606 +/- 0.010762 | -1.038 | 5 |
| full | 5 | 0.905076 | 0.911541 | +0.647 | 1 |

Delta is multi-neighbor minus k=1, in percentage points. Voting reduced validation macro-F1 in
every few-example seed and improved it by 0.647 points with full data. Seed variation measures
sensitivity to the five labeled samples rather than independent datasets, and we do not claim
statistical significance for any of these differences.

![Voting ablation on validation](figures/phase3_ablation.png)

Figure: validation macro-F1 for k=1 and the validated multi-neighbor setting. Error bars show
the sample standard deviation over five seeds in the few-example condition; full data has one
run.
