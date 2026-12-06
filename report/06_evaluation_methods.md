## 6. Evaluation metrics

Macro-F1 is our primary metric. For each of the 77 BANKING77 intents, precision measures the fraction of predictions for that intent that are correct, and recall measures the fraction of messages with that true intent that are routed correctly. F1 is the harmonic mean of precision and recall. Macro-F1 averages the intent-level F1 scores with equal weight. We assign zero to undefined intent-level metrics.

Macro-F1 fits this task because every intent is a workflow that some customer needs, so a router that does well on common requests and badly on rare ones should not look good. The training data is uneven, from 28 to 150 messages per intent, and macro-F1 keeps the large intents from dominating the score. It also exposes a method that ignores most intents: the majority baseline is right on 1.3% of test messages but scores a macro-F1 near zero.

We also report accuracy and per-intent precision, recall, F1, and support. Accuracy is the fraction of all test messages routed correctly. Support is the number of test messages with a given true intent. The confusion matrix places true intents on rows and predicted intents on columns. We rank off-diagonal counts to identify the most frequent directional errors.

For efficiency we report model-loading time, fitting time, mean and 95th-percentile latency per message, peak memory, and cost per 1,000 messages. Latency is measured on single-message predictions after 20 warm-up calls, over 300 calls, and for the embedding methods it includes encoding the message. Cost is the mean latency times 1,000 messages, priced at an assumed hourly hardware rate. Section 5.1 describes the procedure.

We selected model settings using validation macro-F1 before evaluating the frozen configurations on the official test split. For the few-example condition, we report mean macro-F1 and accuracy with sample standard deviations across five training seeds. For full-data models, we report the scores from one run per method.
