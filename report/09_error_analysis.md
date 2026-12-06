## 9. Error analysis

We reviewed the saved test predictions for the validation-selected few-shot model, logistic regression on sentence embeddings, trained with seed 0. It misclassified 499 of 3,080 test messages (16.2%). The three most frequent routing errors were from `supported_cards_and_currencies` to `fiat_currency_support` (15), from `top_up_failed` to `top_up_reverted` (14), and from `beneficiary_not_allowed` to `failed_transfer` (12).

### Overlapping intents

The model routed a question about supported cards and currencies (test ID 883) to `fiat_currency_support`. That intent covers the currency part of the question, while the true intent also covers cards. The model assigned the same prediction to “How are currencies exchanged?” (ID 406). In that example, the verb “exchanged” signals that the user wants to perform an action.

### Ambiguous wording and missing context

“I have a top up that didn't go through. Why?” (ID 2642) leaves it unclear whether the top-up failed initially or was accepted and later reversed. A user who said they were unable to transfer to an account (ID 2162) gave no reason for the failure, making it difficult to infer a restriction on the recipient. Similarly, “How do I locate my card?” (ID 0) could refer to tracking a delivery or finding a card the user already received.

### Explicit detail missed

In test message 767, the user says the ATM gave them the wrong amount of cash and that the app showed a larger amount. The model predicted `cash_withdrawal_not_recognised` even though the user describes making the withdrawal. The mismatch between the cash received and the amount shown in the app supports the true intent, `wrong_amount_of_cash_received`.
