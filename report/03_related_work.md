## 3. Related work

**Dual sentence encoders for intent detection (Casanueva et al., 2020) [2].** The paper that
introduced BANKING77 builds intent classifiers on top of fixed, pretrained sentence encoders
(USE and ConveRT) instead of fine-tuning a large model such as BERT. It tests both the full
training data and few-shot settings with 10 or 30 examples per intent, and finds that the
encoder-based classifiers beat BERT across three intent datasets, with the largest gains in
the few-shot settings, while training in minutes on a single CPU. Our project follows the same
idea of a frozen encoder with a light classifier on top and uses the same 10-per-intent
setting. It differs in using a small, freely available encoder (all-MiniLM-L6-v2), in
choosing between nearest-neighbor voting and logistic regression on validation (logistic
regression was selected), and in comparing against a lexical TF-IDF baseline on our own
frozen splits, with test leakage removed and running time and cost reported alongside accuracy.

**Label errors in BANKING77 (Ying and Thomas, 2022) [4].** This study used two automated methods
to flag suspicious labels and estimated that about 14% of the roughly 10,000 training messages
may be mislabeled. Removing the flagged messages improved their classifier's F1-score by 4.5%,
as the paper reports it. This matters for our evaluation because a share of the "errors" any model makes may be
label problems rather than model mistakes. Unlike that study, we do not relabel or remove data:
two team members independently audit a stratified sample of 154 messages (section 4), and the
error analysis (section 9) treats unclear or overlapping labels as one possible cause of a
wrong prediction.

**SetFit (Tunstall et al., 2022) [5].** SetFit is a few-shot text classification method that
fine-tunes a sentence transformer on pairs of labeled examples with a contrastive objective,
then trains a classification head on the resulting embeddings. It reaches accuracy comparable
to much larger prompt-based methods with few labels and is fast to train. Our approach keeps
the encoder frozen instead: it needs no training of the encoder at all, so fitting is only
encoding and indexing the labeled messages, which keeps it practical on a laptop. The cost is
that the encoder cannot adapt to closely related banking intents, which SetFit's fine-tuning
is designed to do.
