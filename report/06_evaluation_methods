## 6. Evaluation metrics

Macro-F1 is our primary metric. For each of the 77 BANKING77 intents, precision measures the fraction of predictions for that intent that are correct, and recall measures the fraction of messages with that true intent that are routed correctly. F1 is the harmonic mean of precision and recall. Macro-F1 averages the intent-level F1 scores with equal weight. We assign zero to undefined intent-level metrics.

We also report accuracy and per-intent precision, recall, F1, and support. Accuracy is the fraction of all test messages routed correctly. Support is the number of test messages with a given true intent. The confusion matrix places true intents on rows and predicted intents on columns. We rank off-diagonal counts to identify the most frequent directional errors.

We selected model settings using validation macro-F1 before evaluating the frozen configurations on the official test split. For few-shot models, we report mean macro-F1 and accuracy with sample standard deviations across five training seeds. For full-data models, we report the scores from one run per method.