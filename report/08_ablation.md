# 8. Ablation study (draft, Mohandass)

All numbers and the figure below appear in the Ablation study notebook section. This is a
**validation-only** ablation; Artie supplies any final test comparison after choices freeze.

## Question and controlled comparison

Does similarity-weighted voting improve over using only the single nearest example? We
compare k=1 against the best validation choice from {3, 5, 7}, holding the encoder,
normalization, fitting labels, fitting messages and validation messages fixed. We select the
multi-neighbor setting separately by condition, averaging the five fixed seeds in the
few-example condition. This comparison is reported even when k=1 wins the overall grid or
the logistic regression backup is selected. Only k changes within each paired run.

## Results

| Condition | Validated multi k | k=1 macro-F1 | Multi macro-F1 | Delta (F1 points) | Runs |
| --- | --- | --- | --- | --- | --- |
| fewshot | 3 | 0.809986 +/- 0.006013 | 0.799606 +/- 0.010762 | -1.038 | 5 |
| full | 5 | 0.905076 | 0.911541 | +0.647 | 1 |

Few-example values are mean +/- sample SD across five seeds. Full-data uses one fit, so no
SD is available. Delta is multi-neighbor minus k=1, in percentage points (100 times the
macro-F1 difference). The best multi-neighbor setting is k=3 for few-example and k=5 for full.

### Paired few-example runs

| Seed | k=1 | k=3 | Delta (F1 points) |
| --- | --- | --- | --- |
| 0 | 0.808029 | 0.783531 | -2.450 |
| 1 | 0.813417 | 0.807190 | -0.623 |
| 2 | 0.811744 | 0.807058 | -0.469 |
| 3 | 0.800602 | 0.793369 | -0.723 |
| 4 | 0.816139 | 0.806880 | -0.926 |

Voting reduced validation macro-F1 in every few-example seed; its mean change was -1.038
percentage points. Full-data voting improved by 0.647 points. This pattern is consistent
with additional neighbors adding confusing labels when the labeled fitting sample is small,
but the scores alone do not establish that mechanism. We do not claim statistical
significance or a test-set improvement from these validation comparisons. Seed variation
measures sensitivity to the five labeled samples, rather than independent datasets; both
settings share the same validation messages. The best multi-neighbor configuration was
selected on this validation set, so its displayed score is subject to selection optimism.

The ablation supports k=1 for the few-example kNN and k=5 for full-data kNN. Separately,
the embedding logistic regression backup achieved higher validation scores in both
conditions and was chosen before test evaluation (section 5). Thus we do not claim that
the proposed weighted vote is the strongest final router in these experiments.

![Voting ablation on validation](figures/phase3_ablation.png)

Figure: validation macro-F1 for k=1 and the validated multi-neighbor setting. Error bars
show sample SD over five seeds in the few-example condition; full-data has one run.

## Reproduction

`python -m routing.phase3` creates or verifies the saved validation results under
`results/phase3/`. `python -m routing.phase3 --force` recomputes scores from cached embeddings.
The notebook reads those same saved scores, displays every seed, and builds this figure.
No test examples are encoded or classified by this experiment.
