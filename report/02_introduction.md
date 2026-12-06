## 2. Introduction

A bank's support team receives messages about lost cards, failed top-ups, unrecognized
payments, and dozens of other needs. Before anyone can help, each message has to reach the
workflow that handles it. Support teams and the customers waiting on them both need this
routing step to be accurate, and a team that adds a new kind of request needs it to work
before thousands of labeled examples exist.

We treat routing as single-label intent classification. The input is one English customer
message and the output is exactly one of the 77 intents in BANKING77 [1, 2]. For example, "I am
still waiting on my card?" should be routed to `card_arrival`. The dataset gives intents, not
departments, so our system returns an intent as the routing decision. Handling messages
outside the 77 intents and making any financial decision are out of scope.

The task is hard for three reasons. Many intents share vocabulary while meaning different
things: `card_arrival` and `card_delivery_estimate` are both about card delivery. Messages are
short, informal, and sometimes leave out the detail that separates two intents. And with only
10 examples per intent, a classifier may never have seen the words a new customer uses, so a
method that relies on word overlap has little to go on. Some labels in the dataset are also
inconsistent, which limits how high any score can go.

Our question is whether pretrained sentence embeddings route messages better than a standard
word-based baseline when labeled examples are scarce. They do. With 10 examples per intent, a
logistic regression on frozen sentence embeddings reaches a mean test macro-F1 of 0.851,
against 0.675 for TF-IDF with logistic regression. With the full training data the gap narrows
to 0.926 against 0.892.
