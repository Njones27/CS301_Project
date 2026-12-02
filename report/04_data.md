# 4. Data (draft, Nathan)

Every number below is printed in the Data section of `banking77_routing.ipynb`.
Items marked **[pending]** wait on the manual label audit.

## Dataset

We use BANKING77 [1, 2], a public set of English customer-support messages written for a
banking app, released by PolyAI under a CC BY 4.0 license. Each message has exactly one of 77
intent labels, such as `card_arrival` or `top_up_failed`. We downloaded the authors' release
(`train.csv` and `test.csv`) and pin both files with SHA-256 checksums, so the notebook fails
loudly if the upstream files ever change.

The release has 13,083 messages: 10,003 in `train.csv` (35 to 187 per intent, 11.95 words on
average) and 3,080 in `test.csv` (exactly 40 per intent, 10.95 words on average). There are no
missing values, and the files hold only a text and a category column, with no customer
identifiers.

Two examples from the training partition:

| Message | Intent |
|---|---|
| I am still waiting on my card? | `card_arrival` |
| Can it specifically be delivered on a certain date? | `card_delivery_estimate` |

These two intents show why the task is hard: both are about card delivery and share most of
their vocabulary.

## Removing leakage

No message text is repeated exactly, but some repeat with different capitalization, spacing,
or punctuation. We treat two messages as the same text when they have the same words in the
same order, ignoring case and punctuation (apostrophes are dropped; other punctuation counts
as a word break, so `top-up` equals `top up`).

Under this rule, 26 training messages match a test message. We removed all 26 from training
and left the official test set unchanged. The proposal's weaker rule (lowercasing and
collapsing whitespace only) finds 7 of them; the other 19 differ only in punctuation, most
often `top-up` against `top up`.

## Splits

| Set | Messages | Per intent | Used for |
|---|---|---|---|
| Training partition | 7,982 | 28 to 150 | Fitting in the full-data condition |
| Validation | 1,995 | 7 to 37 | Every tuning decision, in both conditions |
| Test (official) | 3,080 | 40 | One final evaluation |
| Few-example fitting set | 770 per seed | 10 | Fitting in the few-example condition |

The 9,977 remaining training messages were divided once, with a fixed seed, into a training
partition and a validation set holding 19.3% to 20.4% of each intent. Messages with matching
text always go to the same side, so no text appears in more than one of the three sets; the
notebook asserts this. The dataset has no user identifiers, so we cannot check whether
messages from one customer land in different sets.

For the few-example condition we drew 10 distinct messages per intent from the training
partition, once for each of five seeds (0 to 4). Every method is fit on the same five samples
of 770 messages. Any two samples share between 67 and 91 messages. Validation labels are used
for tuning in both conditions, so "10 examples per intent" describes the fitting set, not the
total labeling budget.

Split membership is stored in `data/splits/splits_v1.json`. A test rebuilds it from the raw
files and checks that the result is identical.

## Cleaning

The only change to message text is trimming and collapsing whitespace, which affects 466
training and 103 test messages (many begin with a line break). Case, spelling, and
punctuation are kept as written. This step has no parameters, so nothing is learned from
validation or test data. Labels are used exactly as released.

## Near-duplicates

After the exact matches are handled, some messages remain that are rewordings of one another.
Counting pairs whose word sets have a Jaccard index of at least 0.9: 33 pairs between training
and validation, 87 between training and test (involving 1.04% of training messages), and 23
between validation and test. We read these pairs and kept them, because they are separate
messages ("Delete my account now please." and "Please delete my account now.") and real
customers do repeat one another this closely. It is a limitation: a nearest-neighbor method
can benefit from a near-twin in the training set.

## Label quality

Two checks that need no model already show inconsistent labels. In training, "Has my top up
gone through?" is labeled `pending_top_up` and "Has my top-up gone through?" is labeled
`top_up_reverted`. In the test set, "What are the fees for top-ups?" and "What are the fees
for top ups?" carry two different top-up charge intents. Four more near-duplicate pairs across
splits are labeled differently. We never change official test labels.

**[pending]** Two team members independently reviewed a stratified sample of 154 non-test
messages, two per intent, marking each given label correct, wrong, or ambiguous. Agreement,
Cohen's kappa, and the number of labels both reviewers marked wrong go here once the sheets in
`data/audit/` are complete. Reviewer A's sheet is done (141 correct, 10 ambiguous, 3 wrong).
It was drafted with an AI assistant, and Nathan read and kept the 13 flagged verdicts; say so
here and in Contributions.

## Personal information

We scanned all 13,083 messages for email addresses, web addresses, @handles, and runs of six
or more digits (account, card, or phone numbers) and found none. The examples quoted in this
report contain no identifying details.

## Changed since the proposal (for the Conclusion)

- The proposal said we would remove training messages matching the test set after lowercasing
  and collapsing whitespace (7 messages). We also ignore punctuation, which removes 26. The
  extra 19 are the same messages with different punctuation, so leaving them in would have
  leaked test text into training.
- The proposal's dataset statistics were all reproduced exactly.

![Training messages per intent](figures/intent_sizes.png)

Figure: training messages per intent in the full-data condition (median 101; the largest
intent has 5.4 times as many messages as the smallest). The few-example condition uses 10
per intent.
