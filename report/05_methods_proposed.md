### 5.2 Proposed approach

All experimental values below appear in the Methods section of `banking77_routing.ipynb`.

#### Frozen encoder and caching

We use the pretrained `sentence-transformers/all-MiniLM-L6-v2` encoder [3] without
fine-tuning. The model maps each message to 384 dimensions and truncates after 256 word
pieces. We pin revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, use evaluation mode,
and disable parameter gradients. Inputs receive only the whitespace cleaning described
in section 4. We L2-normalize each embedding to unit length, so a dot product is cosine
similarity. This run used CPU inference. The exact encoder/library configuration is printed
in the notebook and saved in `results/phase3/selection.json`.

The fitting partition and validation partition are encoded once each. Every few-example
sample indexes the same fitting embedding matrix, preserving its frozen membership and row
order. Content-addressed caches include ordered cleaned texts, model revision, maximum
length, normalization, device and library versions; labels are not encoder inputs. Cache
writes are atomic. Model weights and embeddings are stored under ignored `data/cache/`
and are not part of the submission zip. No test embeddings were generated while tuning.

#### Cosine nearest neighbors

For each query, we retrieve the k fitting examples with greatest cosine similarity. A label's
score is the sum of max(similarity, 0) for its retrieved examples; the highest score wins.
Clipping avoids treating a negative similarity as negative evidence for an intent. If all
weights are zero, we use the closest example's label. Equal label scores are resolved
alphabetically, and equal neighbor similarities retain fitting-set order. At k=1 this reduces
to nearest-neighbor classification without voting. Prediction uses bounded query batches;
there is no learned encoder or vector index.

We choose k from {1, 3, 5, 7}, separately for the full-data and few-example conditions.
The objective is validation macro-F1 over all 77 intents, with zero_division=0 [6]. For the
few-example condition we maximize the mean across the five fixed seeds, selecting one k
for all five rather than choosing a different setting per seed. Full-data has one fit.
Smaller k wins an exact score tie. Fitting always uses only the 7,982 training messages or
770 messages for the selected few-example seed; validation labels are never added to fitting.

#### Prespecified backup and selection before testing

The proposal's backup is multiclass logistic regression on exactly the same frozen,
normalized embeddings. We use scikit-learn's L2-regularized lbfgs classifier, max_iter=2000,
random_state=301, without scaling or encoder updates. We choose C from {0.1, 1, 10, 100}
using the same validation objective and seed aggregation; a smaller C wins a tie. This C
grid was fixed before the validation run. The backup is used only if its best
validation macro-F1 strictly exceeds the best kNN score; an exact method tie favors kNN.
Both original kNN and its ablation remain available for the final prespecified comparison.

#### Validation tuning results

| Condition | Classifier | Parameter | Validation macro-F1 | Sample SD | Runs |
| --- | --- | --- | --- | --- | --- |
| fewshot | embedding_logreg | 0.1 | 0.730419 | 0.011064 | 5 |
| fewshot | embedding_logreg | 1 | 0.798773 | 0.003698 | 5 |
| fewshot | embedding_logreg | 10 | 0.840834 | 0.010467 | 5 |
| fewshot | embedding_logreg | 100 | 0.840070 | 0.011238 | 5 |
| fewshot | knn | 1 | 0.809986 | 0.006013 | 5 |
| fewshot | knn | 3 | 0.799606 | 0.010762 | 5 |
| fewshot | knn | 5 | 0.784907 | 0.004938 | 5 |
| fewshot | knn | 7 | 0.772980 | 0.003741 | 5 |
| full | embedding_logreg | 0.1 | 0.778443 | n/a (one fit) | 1 |
| full | embedding_logreg | 1 | 0.901171 | n/a (one fit) | 1 |
| full | embedding_logreg | 10 | 0.918472 | n/a (one fit) | 1 |
| full | embedding_logreg | 100 | 0.917912 | n/a (one fit) | 1 |
| full | knn | 1 | 0.905076 | n/a (one fit) | 1 |
| full | knn | 3 | 0.904405 | n/a (one fit) | 1 |
| full | knn | 5 | 0.911541 | n/a (one fit) | 1 |
| full | knn | 7 | 0.906892 | n/a (one fit) | 1 |

#### Frozen choices

| Condition | Best kNN k | Best backup C | Selected method |
| --- | --- | --- | --- |
| fewshot | 1 | 10 | embedding_logreg |
| full | 5 | 10 | embedding_logreg |

Embedding logistic regression (C=10) is selected for both conditions. Few-example macro-F1
is 0.840834 (sample SD 0.010467), compared with 0.809986 for the best kNN (k=1).
Full-data macro-F1 is 0.918472, compared with 0.911541 for the best kNN (k=5).
The saved full-data C=10 versus C=100 gap (about 0.06 percentage points) is smaller
than the roughly 0.4-point numerical variation observed across thread configurations
and machines when teammates reran the selection; we retain the frozen C=10 choice and do not
interpret that margin as meaningful, while logistic regression remained ahead of
kNN in all reported reruns.
These are selection scores on validation, not unbiased estimates of test performance; the
test results are in section 7.

#### Demo

The notebook's final code cell routes three newly authored messages with the selected
few-example seed-0 model. `demo.py` offers the same behavior from the command line. Each
prediction is accompanied by the nearest fitting messages and cosine similarities. Since
the selected model is logistic regression, retrieved examples illustrate proximity rather
than the regression decision. Similarities are not probabilities, and the model has no
out-of-domain rejection rule; it must not be presented as a production banking decision tool.

`routing.phase3.build_router(condition=..., seed=..., method=...)` fits a saved configuration
without retuning, and the test evaluation uses it for every embedding method. The settings and
validation scores were saved in `results/phase3/` before the test evaluation, and no test
labels were used for these choices.
