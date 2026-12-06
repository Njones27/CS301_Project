## 9. Error analysis

All examples below are printed in the Error analysis section of `banking77_routing.ipynb`.

We reviewed the saved test predictions for the validation-selected few-example model, logistic regression on sentence embeddings, fit on seed 0. It misclassified 499 of 3,080 test messages (16.2%). The three most frequent routing errors were from `supported_cards_and_currencies` to `fiat_currency_support` (15), from `top_up_failed` to `top_up_reverted` (14), and from `beneficiary_not_allowed` to `failed_transfer` (12).

| Test ID | Message | True intent | Predicted intent | Cause |
|---|---|---|---|---|
| 883 | What are the cards and currencies that are supported? | `supported_cards_and_currencies` | `fiat_currency_support` | Overlapping intents |
| 406 | How are currencies exchanged? | `exchange_via_app` | `fiat_currency_support` | Overlapping intents |
| 2642 | I have a top up that didn't go through. Why? | `top_up_failed` | `top_up_reverted` | Ambiguous wording or missing context |
| 2162 | I am not able to do a transfer to an account | `beneficiary_not_allowed` | `failed_transfer` | Ambiguous wording or missing context |
| 0 | How do I locate my card? | `card_arrival` | `lost_or_stolen_card` | Ambiguous wording or missing context |
| 767 | The ATM gave me the wrong amount of cash today when I went to withdraw. The app says it was more. | `wrong_amount_of_cash_received` | `cash_withdrawal_not_recognised` | Explicit detail missed |

### Overlapping intents

The model routed a question about supported cards and currencies (ID 883) to `fiat_currency_support`. That intent covers the currency part of the question, while the true intent also covers cards. It made the same prediction for "How are currencies exchanged?" (ID 406), whose true intent is `exchange_via_app`. Both intents are about currencies, but this user asks how to exchange money in the app, not which currencies are supported. With 10 examples per intent, the shared word "currencies" outweighs that difference.

### Ambiguous wording and missing context

"I have a top up that didn't go through. Why?" (ID 2642) leaves it unclear whether the top-up failed at the start or was accepted and later reversed. A user who said they were unable to transfer to an account (ID 2162) gave no reason for the failure, so nothing points to a restriction on the recipient. Similarly, "How do I locate my card?" (ID 0) could refer to tracking a delivery or finding a card the user already received. A person would need to ask a follow-up question to route these reliably.

### Explicit detail missed

In test message 767, the user says the ATM gave them the wrong amount of cash and that the app showed a larger amount. The model predicted `cash_withdrawal_not_recognised` even though the user describes making the withdrawal. The mismatch between the cash received and the amount shown in the app supports the true intent, `wrong_amount_of_cash_received`. Unlike the groups above, this message contains the deciding detail; the model did not weigh it.

### Label conflicts

Some counted errors may be label problems rather than model mistakes (section 4). We searched the 499 misrouted messages for a near-identical message elsewhere in the data, with a word-set Jaccard index of at least 0.9 as in section 4, that carries the intent the model predicted. There are four:

| Test ID | Message | True intent | Predicted intent | Near-identical message with the predicted intent |
|---|---|---|---|---|
| 618 | What are the fees for top-ups? | `top_up_by_bank_transfer_charge` | `top_up_by_card_charge` | Test 2838, "What are the fees for top ups?" |
| 2711 | My transfer is pending. | `balance_not_updated_after_bank_transfer` | `pending_transfer` | Validation 6053, "Is my transfer pending?" |
| 2637 | how many transactions can i make with a disposable card | `get_disposable_virtual_card` | `disposable_card_limits` | Training 4407, "How many active transactions can I make with a disposable card?" |
| 1589 | Why didn't the ATM give me my money? | `declined_cash_withdrawal` | `wrong_amount_of_cash_received` | Training 2385, "Why didn't the ATM give me all my money" |

In the first three, the near-identical message asks the same thing, so the dataset gives one request two different intents and the model's prediction matches one of them. These three are better read as label noise than as routing mistakes. In the last, "all" changes the meaning (some cash against none), so that one is a model error. This search only finds conflicts with a near-identical twin, so it gives a lower bound on label noise among the errors, not an estimate of it.
