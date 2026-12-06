## 10. Conclusion

### What worked

Frozen sentence embeddings were the right tool for routing with few labels. With 10 examples
per intent, logistic regression on all-MiniLM-L6-v2 embeddings reached a mean test macro-F1 of
0.851, which is 17.7 points above TF-IDF logistic regression, and both success targets from
the proposal were met. The approach needs no encoder training, fits in seconds, and routes a
message in about 14 ms on a laptop CPU. Freezing the data splits, the tuning choices, and the
test evaluation in saved files let four people work on separate parts and still reproduce
each other's numbers.

### What did not

The method we proposed, a similarity-weighted vote over several neighbors, was not the best
one. On validation the vote lost to the single nearest neighbor in the few-example condition,
and logistic regression on the same embeddings beat both, so the backup named in the proposal
became the selected model. The ablation confirms on the test set that voting did not help with
few examples. The embedding methods also keep a clear weakness: 499 of 3,080 test messages
were misrouted in the few-example run we inspected, and the most frequent confusions are
between intents that overlap, such as the top-up and currency intents.

### Limitations

- **One dataset.** BANKING77 is English, comes from one banking app, and its messages are
  short and clean. We did not test other languages, other products, or real support traffic.
- **Known intents only.** The router always returns one of the 77 intents. It has no way to
  say that a message fits none of them.
- **Label noise.** Our audit and the published label-noise study both find wrong or unclear
  labels, including in the test set, which we left unchanged. Some counted errors are not
  model errors (section 9 finds three where the same request carries two intents), and some
  correct predictions may match a wrong label.
- **Near-duplicates.** After removing exact matches, 87 near-duplicate pairs remain between
  training and test. They are separate messages, but a nearest-neighbor method can benefit
  from them.
- **Validation labels.** Both conditions tune on 1,995 labeled validation messages, so "10
  examples per intent" describes the fitting set and understates the labeling a real team
  would need.
- **Small margins.** The full-data choice between C=10 and C=100 rests on a margin smaller
  than the variation between machines, and the full-data condition has one run per method, so
  it has no spread to report.
- **Timing.** Latency was measured on one laptop, one message at a time, under a newer Python
  than the pinned environment, and the cost figure depends on an hourly rate we assumed.

### Ethical risks

A wrong route in banking support is not harmless. A message about a lost or stolen card or an
unrecognized payment that goes to the wrong queue delays help when time matters, and some of
the frequent confusions involve such intents: `card_arrival` was routed to
`lost_or_stolen_card` eight times in the run we inspected. The router should support a
person's triage and not replace it: urgent categories need a human check, and the system
should not act on an account. Because it cannot reject unfamiliar messages, anything outside
the 77 intents would be routed somewhere with no warning. The dataset is English only and was
written for one app, so the system may serve customers who write differently less well, and
that was not measured. We used only public data, found no personal identifiers in it, and
quote no identifying details.

### What changed since the proposal

- **Leakage rule.** The proposal matched training and test messages after lowercasing and
  collapsing whitespace, which finds 7 training messages. We also ignore punctuation, which
  finds 26, and removed all of them. The extra ones are the same messages with different
  punctuation, so keeping them would have leaked test text into training.
- **Selected model.** The proposal's main method was nearest-neighbor voting, with logistic
  regression on the same embeddings as a backup to be chosen on validation. Validation chose
  the backup in both conditions, before any test scoring. We still report the nearest-neighbor
  methods on the test set.
- **Test evaluation in two runs.** The proposal planned one final test run. The first run
  scored the baselines and the selected model. A code review then found that the
  nearest-neighbor configurations had been left out, and a second run afterward scored them.
  Every configuration was frozen before the first run and nothing was tuned afterward.
- **Ablation.** The proposal's ablation compared k=1 with a multi-neighbor vote. We kept it
  and added two rows on the test set: the classifier and the representation each replaced in
  turn.
- **Label audit.** The two reviews were done independently as planned, with reviewer A's first
  pass drafted by an AI assistant. We report the disagreements instead of a reconciled
  verdict.
- **Cost.** The proposal said any dollar estimate would state its hardware rate. We state it
  ($0.10 per machine-hour), but it is an assumed figure and not a measured price.
