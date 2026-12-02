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

## Layout

| Path | What it is |
|---|---|
| `banking77_routing.ipynb` | The notebook we submit. Headings match the report. |
| `routing/data.py` | Download, leakage removal, splits, few-example samples, label-audit helpers |
| `data/splits/splits_v1.json` | Frozen split membership. Do not edit; every method loads this. |
| `data/audit/` | Label-audit sheets for the two reviewers, plus the list of intents |
| `tests/test_data.py` | Checks on the splits (no leakage, sizes, reproducibility) |
| `scripts/run_notebook.py` | Runs the notebook in a fresh kernel and saves the outputs |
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
