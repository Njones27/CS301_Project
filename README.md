# Routing Customer Messages with Few Examples

CS 301 (Practical Programming for Artificial Intelligence) course project.
Team: Mohandass Kannan, Nathan Jones, Kevin Nguyen, Artie Reginelli.

We classify BANKING77 customer messages into 77 intents and ask whether sentence-embedding
nearest neighbors beat TF-IDF logistic regression when only 10 labeled messages per intent
are available. Who does what is in [WORK_BREAKDOWN.md](WORK_BREAKDOWN.md).

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows (PowerShell), use Python 3.12 and call the environment directly:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_notebook.py banking77_routing.ipynb
.\.venv\Scripts\python.exe -m pytest
```

## Run

Open `banking77_routing.ipynb`, restart the kernel, and run all cells. Or, from the command line:

```bash
python scripts/run_notebook.py banking77_routing.ipynb
```

The first run downloads the two BANKING77 files (about 1 MB) into `data/raw/` and checks their
SHA-256 checksums. No API key is needed.

```bash
python -m pytest
```

runs the checks on the frozen data splits.

## Phase 3: embeddings, validation, and demo

Use the environment's Python (on Windows, `.\.venv\Scripts\python.exe`):

```bash
python -m routing.phase3
python demo.py
python demo.py "My card has not arrived yet" "I do not recognize this payment"
python demo.py --condition full --json "How can I change my address?"
```

The first command downloads the pinned `sentence-transformers/all-MiniLM-L6-v2` encoder
(no API key), caches normalized training/validation embeddings under `data/cache/`, and
compares kNN `k = 1, 3, 5, 7` and embedding logistic regression `C = 0.1, 1, 10, 100`.
It uses validation macro-F1 only, averaging all five seeds for the few-example condition.
It saves every candidate score, the paired ablation, and the selected settings under
`results/phase3/`. Re-runs load matching saved results. To recompute validation scores
using cached embeddings, run `python -m routing.phase3 --force`. If a saved selection
exists, this writes all rerun artifacts to a new `results/phase3/reruns/run-*` directory
and prints its path; it never overwrites the frozen scores or choices. The demo and
`build_router` continue using the frozen selection. A changed data/model/package
fingerprint requires a compatible environment or a separately reviewed new experiment;
`--force` does not make the original frozen selection compatible with that environment.
The notebook shows these same tables and finishes with three new-message demonstrations.

The current validation-selected model is embedding logistic regression (`C=10`) in both
conditions. The demo defaults to few-example seed 0; `--seed 0` through `--seed 4` choose
the other frozen samples. It prints the intent and nearest **fitting** examples with cosine
similarities. For the backup, these examples illustrate embedding proximity, rather than
the logistic regression decision. Similarities are not confidence probabilities. No model
has an out-of-domain rejection rule. Large model/data/cache files must stay out of the zip.

For full-data logistic regression, the saved C=10 versus C=100 gap is about 0.06
percentage points, smaller than the roughly 0.4-point variation observed across
thread configurations and machines. Keep the frozen C=10 choice; a rerun selecting
C=100 does not establish a meaningful improvement. See report section 5 for the caveat.

For Artie's final evaluation (do not tune on the test set):

```python
from routing.data import load_splits
from routing.phase3 import build_router

splits = load_splits()
router = build_router(condition="fewshot", seed=0, method="selected")
# Phase 4 only, once choices for ALL methods are frozen:
# predictions = router.predict(splits.test["text"])
```

Repeat the few-example condition for all five seeds and use `condition="full"` for the
full-data model. `method` can also be `knn`, `knn_1`, `knn_multi`, or `embedding_logreg`
to retain the original method and ablation in the prespecified final comparison.
Each router supports `fit(texts, labels)` and `predict(texts) -> list[str]`;
`build_router` returns an already fitted router, using training labels only.
`routing.metrics.macro_f1` (also available from `routing.phase3` and `routing.baselines`)
specifies `average="macro"`, all 77 labels, `zero_division=0`;
Artie's shared metric should use the same definition.

For Kevin's timing measurements, set `router.encoder.use_cache = False` **after fitting**,
warm up the loaded encoder, then time `router.predict` on messages. This includes encoding
and classification instead of timing a disk-cache hit. Measure loading and fitting
separately; Phase 3's validation scores do not establish the latency or cost targets.
Report drafts are in `report/05_methods_proposed.md` and `report/08_ablation.md`.

## Building the submission

When the report is assembled, restart and run the notebook, then check and build:

```bash
python scripts/run_notebook.py banking77_routing.ipynb
python scripts/build_submission.py --report path/to/report.pdf --check
python scripts/build_submission.py --report path/to/report.pdf
```

`--check` runs every check and lists the files and their total size without writing anything.
The last command writes `submission.zip` in this folder (`--output` changes the path), or
prints one `FAIL` line per problem and writes nothing. It refuses when the report is missing or
is not a PDF or Word file; when the notebook was not restarted and run top to bottom (a cell
without an execution count, a saved error, counts that are not 1 to n), lacks one of the
report's headings, or does not end with the demo cell; when `requirements.txt` has a package
without `==version`; when a file is over 5 MB (`--max-mb`); and when anything looks like an API
key, token, or password. `WARNING` lines (a section with no code cell) do not stop the build.

The zip holds the report, the notebook, `requirements.txt`, this README, `demo.py`,
`run_evaluation.py` when it exists, `routing/`,
`data/splits/`, `data/audit/`, `results/`, `scripts/`, and `tests/`. Downloads and caches
(`data/raw/`, `data/cache/`, `.venv/`) never go in, and neither do exploratory Phase 3 reruns
(`results/phase3/reruns/`). The script cannot read the report, so check
by hand that it has the title, all four names, sections 1 to 10, Contributions, and References,
and that every number and figure in it appears in the notebook output.

## Layout

| Path | What it is |
|---|---|
| `banking77_routing.ipynb` | The notebook we submit. Headings match the report. |
| `routing/data.py` | Download, leakage removal, splits, few-example samples, label-audit helpers |
| `data/splits/splits_v1.json` | Frozen split membership. Do not edit; every method loads this. |
| `data/audit/` | Label-audit sheets for the two reviewers, plus the list of intents |
| `tests/test_data.py` | Checks on the splits (no leakage, sizes, reproducibility) |
| `tests/test_build_submission.py` | Checks on the packaging script, on small temporary trees |
| `scripts/run_notebook.py` | Runs the notebook in a fresh kernel and saves the outputs |
| `scripts/build_submission.py` | Checks the submission checklist and builds the zip for Canvas |
| `report/` | Report drafts and figures |
| `Project Docs/` | Course handouts and our proposal |

## Using the data

```python
from routing.data import load_splits, FEWSHOT_SEEDS

splits = load_splits()
splits.train            # 7,982 messages: the full-data fitting set
splits.val              # 1,995 messages: use for every tuning decision
splits.test             # 3,080 messages: the official test set, for the single final run
splits.fewshot(seed)    # 770 messages (10 per intent) for each seed in FEWSHOT_SEEDS
splits.labels           # the 77 intent names, sorted
```

Each is a DataFrame indexed by `id` with columns `text` and `label`.

## Label audit (manual)

Two reviewers each judge the same 154 messages (two per intent) without looking at the other's
sheet. Reviewer A fills in `data/audit/label_audit_reviewer_A.csv`, reviewer B the `_B` file.
For every row:

- `verdict`: `correct`, `wrong`, or `ambiguous` (the message fits the given label and another one about equally)
- `suggested_label`: when the verdict is `wrong` or `ambiguous`, the better intent from `data/audit/intents.txt`
- `notes`: optional

When both sheets are complete, re-run the notebook; the Label audit cell reports agreement and
lists the disagreements to discuss.
