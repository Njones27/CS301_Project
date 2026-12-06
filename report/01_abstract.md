## 1. Abstract

Banks must work out what a customer needs before a message can reach the right support
workflow. We route English banking messages to one of 77 intents (BANKING77) when only 10
labeled examples per intent are available. We compare a majority-class baseline, TF-IDF with
logistic regression, and a frozen sentence encoder (all-MiniLM-L6-v2) followed by either
similarity-weighted nearest-neighbor voting or logistic regression. Every setting was chosen on
a validation set, which selected logistic regression on the embeddings. On the official test
set this model reaches a mean macro-F1 of 0.851 over five few-example samples, against 0.675
for TF-IDF logistic regression, a gain of 17.7 percentage points. With the full training data
the scores are 0.926 and 0.892. Voting across several neighbors did not help with few examples.
Routing takes about 14 ms per message on a laptop CPU.
