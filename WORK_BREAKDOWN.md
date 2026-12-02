# Work breakdown: Routing Customer Messages with Few Examples

Shared copy for the team: https://claude.ai/artifact/BBnX2YqDVQKS5ZQnMSiWzj

CS 301 final submission (20 points). Sources: `Project Docs/project_instructions.pdf` (what is graded)
and `Project Docs/CS 301 Project Proposal (1).pdf` (what we promised).

The proposal has four phases and we have four people, so each person owns one phase end to end:
the code, the matching notebook section, and the matching report sections. Nathan has Phase 1.
The other three assignments are a proposal; swap freely, but keep one owner per phase.

| Owner | Phase | Code | Notebook heading | Report sections |
|---|---|---|---|---|
| **Nathan Jones** | 1. Data and infrastructure | `routing/data.py` | Setup, Data | 4 Data |
| **Kevin Nguyen** | 2. Baselines and efficiency | `routing/baselines.py`, `routing/timing.py` | Methods (baselines) | 3 Related work, 5 Methods (baselines) |
| **Mohandass Kannan** | 3. Proposed approach, ablation, demo | `routing/knn.py`, `demo.py` | Methods (proposed), Ablation study, Demo | 5 Methods (proposed), 8 Ablation study |
| **Artie Reginelli** | 4. Evaluation and report assembly | `routing/evaluate.py` | Evaluation metrics, Results, Error analysis | 6 Evaluation metrics, 7 Results, 9 Error analysis |
| Everyone | | | | 1 Abstract, 2 Introduction, 10 Conclusion, Contributions, References |

## Order of work

1. Phase 1 is done first because everything else loads its frozen splits (status: **done**, see below).
2. Phases 2 and 3 run in parallel. Both tune on validation macro-F1 only.
3. Artie's `macro_f1` helper lands early so Phases 2 and 3 score validation the same way.
4. When every model choice is frozen, Phase 4 runs the test set **once**. Nobody tunes after that.
5. Report assembly, restart-and-run-all, zip.

## Nathan Jones: Phase 1, data and infrastructure

- [x] Repo scaffold, `requirements.txt` with pinned versions, `.gitignore`, README
- [x] Download BANKING77 in code with SHA-256 checks (no data files in the zip)
- [x] Reproduce the proposal's statistics (sizes, intents, lengths, duplicate counts)
- [x] Remove training messages that match a test message (leakage)
- [x] Fixed validation split, about 20% per intent, matching texts kept together
- [x] Few-example samples: 10 per intent, five fixed seeds, 770 messages each
- [x] Near-duplicate inspection across training/validation and training/test
- [x] Scan for personal identifiers before quoting examples
- [x] Freeze everything in `data/splits/splits_v1.json`; tests in `tests/test_data.py`
- [x] Notebook sections Setup and Data, with section stubs for the other phases
- [x] Draft of report section 4 in `report/04_data.md`
- [x] **Manual:** label audit, reviewer A, in `data/audit/label_audit_reviewer_A.csv`. All 154 messages judged (141 correct, 10 ambiguous, 3 wrong). Drafted with an AI assistant; Nathan read the 13 flagged rows and kept them all.
- [ ] Review Kevin's code
- [ ] Final packaging: restart kernel, run all, save outputs, build the zip

## Kevin Nguyen: Phase 2, baselines and efficiency

- [ ] Majority-class baseline; alphabetical tie-break when counts tie (they always tie in the few-example sets)
- [ ] TF-IDF (word unigrams and bigrams) with multiclass logistic regression; fit the vectorizer on the fitting set only
- [ ] Choose the regularization strength `C` from a fixed grid by validation macro-F1, separately for the few-example and full-data conditions
- [ ] Run both baselines in both conditions; few-example runs use all five seeds
- [ ] `routing/timing.py`: mean and 95th-percentile latency per message after warm-up, model-loading time, fit/index time, peak memory, and cost per 1,000 messages (state the hardware-hour rate). Used for every method, including Mohandass's
- [ ] **Manual:** label audit, reviewer B. Fill in `data/audit/label_audit_reviewer_B.csv` without looking at sheet A, then meet Nathan to discuss disagreements
- [ ] Report: 3 Related work (Casanueva et al. 2020; the BANKING77 label-noise study; one few-shot intent method), 5 Methods (baselines)
- [ ] Review Mohandass's code

## Mohandass Kannan: Phase 3, proposed approach, ablation, demo

- [x] Encode with frozen `sentence-transformers/all-MiniLM-L6-v2`, L2-normalize, cache embeddings to disk so re-runs are fast
- [x] Nearest-neighbor classifier with cosine similarity and similarity-weighted voting
- [x] Choose `k` from {1, 3, 5, 7} by validation macro-F1
- [x] Ablation: `k = 1` (no voting) against the validated multi-neighbor variant, same encoder and same labeled samples
- [x] Backup from the proposal: logistic regression on the same frozen embeddings. Decide on validation data whether it is used, before any test run
- [x] Demo: final notebook cell that routes two or three new messages and shows the nearest training examples; `demo.py` command-line version with a short README section
- [x] Report: 5 Methods (proposed approach, how `k` was chosen), 8 Ablation study
- [ ] Review Artie's code (pending: `routing/evaluate.py` has not landed)

Phase 3 implementation and validation outputs are in `routing/knn.py`, `routing/phase3.py`,
`results/phase3/`, and the executed notebook. The few-example kNN selects `k=1`; full-data
selects `k=5`. The embedding logistic regression backup (`C=10`) wins validation in both
conditions and is selected before test evaluation. The paired ablation compares `k=1`
against `k=3` for few-example and `k=5` for full-data. All these scores are validation-only;
Artie's final test evaluation and Kevin's shared efficiency measurements remain pending.
Report drafts: `report/05_methods_proposed.md`, `report/08_ablation.md`.
AI assistance was used for this implementation, tests and draft prose; Mohandass should
review the code and scientific claims and include this assistance in Contributions.

## Artie Reginelli: Phase 4, evaluation and report assembly

- [ ] `routing/evaluate.py`: macro-F1 (main), accuracy, per-intent precision and recall, confusion matrix, most-confused intent pairs
- [ ] One final test evaluation over every prespecified method, condition, and seed. Save predictions to a file so later cells load them
- [ ] Results table: mean and standard deviation over the five seeds for few-example runs, plus the full-data runs, plus Kevin's efficiency numbers
- [ ] State whether the success targets were met: few-example macro-F1 at least 5 points above TF-IDF logistic regression and above majority; mean inference under one second per message
- [ ] Error analysis: at least five wrong test examples, grouped by cause (close intents, short or vague messages, suspected label errors from the audit, and so on)
- [ ] Report: 6 Evaluation metrics, 7 Results, 9 Error analysis; assemble the full report PDF
- [ ] Review Nathan's code

## Shared

- [ ] Abstract (150 words at most), Introduction, Conclusion (what worked, limitations, ethical risks, what changed since the proposal)
- [ ] Contributions: one entry per member, plus one sentence on how the team used AI assistants
- [ ] References: BANKING77 [1, 2], all-MiniLM-L6-v2 [3], scikit-learn, Sentence Transformers, anything else reused
- [ ] Check that every number and figure in the report appears in the notebook output

## How the pieces fit together

Everyone loads the same frozen data:

```python
from routing.data import load_splits, FEWSHOT_SEEDS

splits = load_splits()        # downloads and verifies the data on first use
splits.train                  # full-data fitting set: id index, columns text, label
splits.val                    # validation set, for every tuning decision
splits.test                   # official test set; Phase 4 only, once
splits.fewshot(seed)          # 770 fitting messages, for seed in FEWSHOT_SEEDS
splits.labels                 # the 77 intents, sorted
```

Suggested contract for every method, so the evaluation code can treat them alike:
`fit(texts, labels)` then `predict(texts) -> list of intent names`.

To keep four people out of each other's way in one notebook, put logic in your own
`routing/*.py` module and keep your notebook cells short calls into it. One person at a time
edits `banking77_routing.ipynb`; pull before you open it.

## Submission checklist (from the instructions handout)

- [ ] One zip: report (PDF or Word), `banking77_routing.ipynb`, `requirements.txt`, `routing/`, `data/splits/`, `data/audit/`, README
- [ ] Report has title, all four names, sections 1 to 10 in order, Contributions, References
- [ ] Notebook: kernel restarted, all cells run top to bottom with no errors, outputs saved
- [ ] Notebook headings match the report: Data, Methods, Evaluation metrics, Results, Ablation study, Error analysis
- [ ] Notebook ends with a demo cell on two or three new inputs
- [ ] Any step over ten minutes saves its results to a file that a later cell loads
- [ ] No large data or model files in the zip; no API keys or passwords anywhere
- [ ] `requirements.txt` lists packages with versions
