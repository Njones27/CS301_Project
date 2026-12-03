"""Phase 1 data pipeline for BANKING77: download, leakage removal, frozen splits.

Everyone else only needs::

    from routing.data import load_splits
    splits = load_splits()

The split membership lives in ``data/splits/splits_v1.json`` (committed). ``build_splits``
is the code that produced it and is kept so the file can be regenerated and checked.
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SPLITS_PATH = ROOT / "data" / "splits" / "splits_v1.json"
AUDIT_DIR = ROOT / "data" / "audit"

# Authors' release (CC BY 4.0). The checksums pin the exact files we inspected.
BASE_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}

SPLIT_SEED = 301
VAL_FRACTION = 0.20
FEWSHOT_SEEDS = (0, 1, 2, 3, 4)
FEWSHOT_PER_INTENT = 10
AUDIT_SEED = 301
AUDIT_PER_INTENT = 2
AUDIT_REVIEWERS = ("A", "B")
AUDIT_VERDICTS = ("correct", "wrong", "ambiguous")

_APOSTROPHE = re.compile(r"['\u2019]")
_WORD = re.compile(r"\w+")


# --------------------------------------------------------------------------- text

def clean_text(text: str) -> str:
    """The only cleaning applied to model inputs: trim and collapse whitespace."""
    return " ".join(text.split())


def match_key(text: str, ignore_punctuation: bool = True) -> str:
    """Key under which two messages count as the same text.

    By default: the same words in the same order, ignoring case and punctuation.
    Apostrophes are dropped ("don't" = "dont") and any other punctuation is a word
    break ("top-up" = "top up"). With ``ignore_punctuation=False`` this is the
    proposal's weaker rule: lowercase and collapse whitespace only.
    """
    text = text.lower()
    if not ignore_punctuation:
        return " ".join(text.split())
    return " ".join(_WORD.findall(_APOSTROPHE.sub("", text)))


# ---------------------------------------------------------------------------- raw

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def splits_sha256(path: Path = SPLITS_PATH) -> str:
    """SHA-256 of the frozen splits file, the same on every machine.

    Saved tuning results record this to detect a changed split. Git on Windows can check
    the file out with CRLF line endings, so those are folded to LF before hashing;
    otherwise results saved on one platform look stale on another.
    """
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def download_raw(raw_dir: Path = RAW_DIR) -> None:
    """Download train.csv and test.csv if missing, and verify their checksums."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = raw_dir / name
        if not path.exists():
            # certifi's CA bundle: python.org builds on macOS ship without root certificates.
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(BASE_URL + name, timeout=60, context=context) as response:
                path.write_bytes(response.read())
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"{path} has SHA-256 {actual}, expected {expected}. "
                "Delete the file to download it again; if it still differs, the upstream "
                "release changed and the frozen splits no longer apply."
            )


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) exactly as released, indexed by row number (``id``).

    Columns: ``text`` (untouched) and ``label`` (the release's ``category``).
    """
    download_raw(raw_dir)
    frames = []
    for name in ("train.csv", "test.csv"):
        df = pd.read_csv(raw_dir / name).rename(columns={"category": "label"})
        df.index.name = "id"
        frames.append(df)
    return frames[0], frames[1]


# ------------------------------------------------------------------------- splits

def build_splits(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Compute split membership from the raw release. Deterministic.

    1. Drop training messages whose match key appears in the test set.
    2. Validation: per intent, whole groups of matching texts until about 20% is reached.
    3. Few-example sets: per seed, 10 distinct texts per intent from the training partition.
    4. Label-audit sample: 2 distinct texts per intent from training + validation.
    """
    key = train["text"].map(match_key)
    leaked = key.isin(set(test["text"].map(match_key)))
    pool = train.loc[~leaked].assign(key=key[~leaked])
    # A group of matching texts normally has one label. Where the release labels the same
    # text two ways, the group still moves as a unit, counted under its first label.
    pool["home"] = pool.groupby("key")["label"].transform("first")

    rng = np.random.default_rng(SPLIT_SEED)
    val_ids: list[int] = []
    for _, intent in pool.groupby("home", sort=True):
        target = int(np.floor(VAL_FRACTION * len(intent) + 0.5))
        groups = [g.index.tolist() for _, g in intent.groupby("key", sort=True)]
        taken = 0
        for i in rng.permutation(len(groups)):
            if taken >= target:
                break
            val_ids += groups[i]
            taken += len(groups[i])
    val_ids.sort()
    train_part = pool.drop(index=val_ids)

    def sample_per_intent(frame: pd.DataFrame, n: int, seed: int) -> list[int]:
        rng = np.random.default_rng(seed)
        distinct = frame[~frame["key"].duplicated()]
        ids: list[int] = []
        for _, intent in distinct.groupby("label", sort=True):
            ids += rng.choice(intent.index.to_numpy(), size=n, replace=False).tolist()
        return sorted(ids)

    return {
        "version": 1,
        "source": {"base_url": BASE_URL, "sha256": SHA256},
        "params": {
            "split_seed": SPLIT_SEED,
            "val_fraction": VAL_FRACTION,
            "fewshot_seeds": list(FEWSHOT_SEEDS),
            "fewshot_per_intent": FEWSHOT_PER_INTENT,
            "audit_seed": AUDIT_SEED,
            "audit_per_intent": AUDIT_PER_INTENT,
            "match_key": "same lowercase word sequence; apostrophes dropped, other punctuation is a word break",
        },
        "excluded_train_ids": train.index[leaked].tolist(),
        "train_ids": train_part.index.tolist(),
        "val_ids": val_ids,
        "fewshot_ids": {
            str(seed): sample_per_intent(train_part, FEWSHOT_PER_INTENT, seed)
            for seed in FEWSHOT_SEEDS
        },
        "audit_ids": sample_per_intent(pool, AUDIT_PER_INTENT, AUDIT_SEED),
    }


def freeze_splits(path: Path = SPLITS_PATH) -> dict:
    """Build the splits and write them to ``path``. Run once; the file is committed."""
    spec = build_splits(*load_raw())
    path.parent.mkdir(parents=True, exist_ok=True)
    # One top-level key per line: valid JSON that stays readable despite the long id lists.
    lines = [f" {json.dumps(k)}: {json.dumps(v)}" for k, v in spec.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return spec


@dataclass(frozen=True)
class Splits:
    """Frozen data splits. Frames are indexed by ``id`` with columns ``text``, ``label``.

    ``train`` is the full-data fitting set, ``val`` is for every tuning decision, and
    ``test`` is the untouched official test set (its ids are rows of test.csv).
    ``excluded`` holds the training messages dropped because they match a test message.
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    excluded: pd.DataFrame
    audit: pd.DataFrame
    fewshot_ids: dict[int, list[int]]
    labels: list[str]
    spec: dict

    def fewshot(self, seed: int) -> pd.DataFrame:
        """The 10-per-intent fitting set for one of ``FEWSHOT_SEEDS``."""
        return self.train.loc[self.fewshot_ids[seed]]


def load_splits(path: Path = SPLITS_PATH, raw_dir: Path = RAW_DIR) -> Splits:
    """Load the frozen splits, downloading and verifying the raw data if needed."""
    spec = json.loads(path.read_text())
    if spec["source"]["sha256"] != SHA256:
        raise ValueError(f"{path} was built from different raw files than this code expects.")
    train, test = load_raw(raw_dir)
    for df in (train, test):
        df["text"] = df["text"].map(clean_text)
    return Splits(
        train=train.loc[spec["train_ids"]],
        val=train.loc[spec["val_ids"]],
        test=test,
        excluded=train.loc[spec["excluded_train_ids"]],
        audit=train.loc[spec["audit_ids"]],
        fewshot_ids={int(seed): ids for seed, ids in spec["fewshot_ids"].items()},
        labels=sorted(train["label"].unique()),
        spec=spec,
    )


# ----------------------------------------------------------------- near duplicates

def similar_pairs(a: pd.DataFrame, b: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:
    """Pairs (one message from ``a``, one from ``b``) whose word sets overlap heavily.

    Similarity is the Jaccard index of the two messages' sets of lowercase word tokens,
    so 1.0 means the same words in any order. Nothing is learned from the data.
    """
    tokens = CountVectorizer(binary=True, token_pattern=r"(?u)\b\w+\b")
    tokens.fit(pd.concat([a["text"], b["text"]]))
    A, B = tokens.transform(a["text"]), tokens.transform(b["text"])
    shared = (A @ B.T).toarray()
    union = A.sum(axis=1).A1[:, None] + B.sum(axis=1).A1[None, :] - shared
    jaccard = np.divide(shared, union, out=np.zeros(shared.shape), where=union > 0)
    i, j = np.nonzero(jaccard >= threshold)
    pairs = pd.DataFrame(
        {
            "jaccard": jaccard[i, j].round(3),
            "id_a": a.index[i],
            "text_a": a["text"].to_numpy()[i],
            "label_a": a["label"].to_numpy()[i],
            "id_b": b.index[j],
            "text_b": b["text"].to_numpy()[j],
            "label_b": b["label"].to_numpy()[j],
        }
    )
    return pairs.sort_values(["jaccard", "id_a", "id_b"], ascending=[False, True, True]).reset_index(drop=True)


# -------------------------------------------------------------------- label audit

def audit_sheet_path(reviewer: str, audit_dir: Path = AUDIT_DIR) -> Path:
    return audit_dir / f"label_audit_reviewer_{reviewer}.csv"


def write_audit_sheets(splits: Splits, audit_dir: Path = AUDIT_DIR, overwrite: bool = False) -> list[Path]:
    """Write one blank review sheet per reviewer. Existing sheets are never overwritten
    unless ``overwrite`` is set, so filled-in reviews are safe."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    sheet = splits.audit.rename(columns={"label": "given_label"}).assign(
        verdict="", suggested_label="", notes=""
    )
    written = []
    for reviewer in AUDIT_REVIEWERS:
        path = audit_sheet_path(reviewer, audit_dir)
        if overwrite or not path.exists():
            sheet.to_csv(path)
            written.append(path)
    (audit_dir / "intents.txt").write_text("\n".join(splits.labels) + "\n")
    return written


def read_audit_sheet(reviewer: str, audit_dir: Path = AUDIT_DIR) -> pd.DataFrame:
    sheet = pd.read_csv(audit_sheet_path(reviewer, audit_dir), index_col="id", keep_default_na=False)
    sheet["verdict"] = sheet["verdict"].str.strip().str.lower()
    unknown = set(sheet["verdict"]) - set(AUDIT_VERDICTS) - {""}
    if unknown:
        raise ValueError(f"Reviewer {reviewer}: verdict must be one of {AUDIT_VERDICTS}, got {sorted(unknown)}")
    return sheet


def audit_summary(audit_dir: Path = AUDIT_DIR) -> dict:
    """Progress and, once both reviewers have finished, agreement on the label audit."""
    a, b = (read_audit_sheet(r, audit_dir) for r in AUDIT_REVIEWERS)
    done = {r: int((s["verdict"] != "").sum()) for r, s in zip(AUDIT_REVIEWERS, (a, b))}
    summary: dict = {"messages": len(a), "reviewed": done, "complete": min(done.values()) == len(a)}
    if not summary["complete"]:
        return summary

    agree = a["verdict"] == b["verdict"]
    p_observed = float(agree.mean())
    p_chance = sum(float((a["verdict"] == v).mean() * (b["verdict"] == v).mean()) for v in AUDIT_VERDICTS)
    summary["verdict_counts"] = {
        r: s["verdict"].value_counts().reindex(AUDIT_VERDICTS, fill_value=0).to_dict()
        for r, s in zip(AUDIT_REVIEWERS, (a, b))
    }
    summary["agreement"] = round(p_observed, 4)
    summary["cohen_kappa"] = round((p_observed - p_chance) / (1 - p_chance), 4) if p_chance < 1 else 1.0
    summary["both_wrong"] = int(((a["verdict"] == "wrong") & (b["verdict"] == "wrong")).sum())
    summary["disagreements"] = a.loc[~agree, ["text", "given_label"]].assign(
        verdict_A=a.loc[~agree, "verdict"], verdict_B=b.loc[~agree, "verdict"]
    )
    return summary


if __name__ == "__main__":
    spec = freeze_splits()
    print(f"Wrote {SPLITS_PATH.relative_to(ROOT)}: "
          f"{len(spec['train_ids'])} train, {len(spec['val_ids'])} validation, "
          f"{len(spec['excluded_train_ids'])} excluded.")
    for path in write_audit_sheets(load_splits()):
        print(f"Wrote {path.relative_to(ROOT)}")
