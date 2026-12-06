"""Check the submission checklist and build the zip for Canvas.

    python scripts/build_submission.py --report report.pdf --check   # checks only, no zip
    python scripts/build_submission.py --report report.pdf           # writes submission.zip

The checks come from "Submission checklist" in WORK_BREAKDOWN.md, which restates
`Project Docs/project_instructions.pdf`. Nothing is written unless every check passes.

What goes in the zip (INCLUDE below), and why:

- the report, `banking77_routing.ipynb`, `requirements.txt`, `README.md`, `routing/`,
  `data/splits/`, `data/audit/`: named by the checklist.
- `results/`: the notebook loads the saved Phase 3 selections from it instead of recomputing
  them, and the handout asks that slow steps save results which a later cell loads.
- `demo.py`, `scripts/`: the handout says extra scripts go in the zip with a README that
  explains how to run them, and the README does (`demo.py`, `scripts/run_notebook.py`).
- `run_evaluation.py`, when it exists at the top level: it is the final test evaluation that
  writes `results/phase4/`. It is optional here because it may live under `scripts/` instead,
  which is collected anyway.
- `tests/`: the README tells the reader to run `python -m pytest`, and `requirements.txt`
  pins pytest, so the command has to work from the unzipped folder.

Left out: `report/` (drafts and figures; the assembled report replaces them, and the notebook
recreates `report/figures/` when it runs), `Project Docs/` (the course's handouts),
`WORK_BREAKDOWN.md` and `tasks/` (team planning), and everything downloaded or generated
(`data/raw/`, `data/cache/`, `.venv/`).

Caches that appear whenever the code runs (`__pycache__`, `.ipynb_checkpoints`,
`.pytest_cache`, `.DS_Store`, `*.pyc`) are skipped while collecting, so a build straight after
"restart and run all" works. The forbidden-path check still runs on the final file list, so a
later edit to INCLUDE cannot let downloads, the environment, or a cache into the zip.

`results/phase3/reruns/` is skipped the same way. `python -m routing.phase3 --force` writes
exploratory reruns there, and they must not accompany the frozen selection the notebook loads.

Not checked here (a person must): the report's title, names, and sections; that every number
and figure in the report appears in the notebook output; that the demo cell uses two or three
new inputs; that steps over ten minutes load saved results. The report itself is not scanned
for secrets because PDF and Word files are not plain text.
"""
import argparse
import fnmatch
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = "banking77_routing.ipynb"
REQUIREMENTS = "requirements.txt"
INCLUDE = (NOTEBOOK, REQUIREMENTS, "README.md", "demo.py",
           "routing", "data/splits", "data/audit", "results", "scripts", "tests")
OPTIONAL = ("run_evaluation.py",)  # top-level files that go in when present
DEFAULT_OUTPUT = "submission.zip"
DEFAULT_MAX_MB = 5.0

REPORT_MAGIC = {".pdf": b"%PDF", ".docx": b"PK", ".doc": b"\xd0\xcf\x11\xe0"}
REQUIRED_HEADINGS = ("Data", "Methods", "Evaluation metrics", "Results", "Ablation study", "Error analysis")

SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
SKIP_FILES = (".DS_Store", "*.pyc")
SKIP_PREFIXES = ("results/phase3/reruns/",)
FORBIDDEN_DIRS = {"__pycache__", ".git", ".venv"}
FORBIDDEN_PREFIXES = ("data/raw/", "data/cache/")

SECRET_NAMES = (".env", ".env.*", "*.pem", "*.key", "id_rsa", "id_ed25519", ".netrc", "credentials.json")
SECRET_PATTERNS = {
    "API key (sk-...)": r"\bsk-[A-Za-z0-9_-]{20,}",
    "AWS access key id": r"\bAKIA[0-9A-Z]{16}\b",
    "GitHub token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "Hugging Face token": r"\bhf_[A-Za-z0-9]{30,}",
    "Google API key": r"\bAIza[0-9A-Za-z_-]{35}",
    "Slack token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "hard-coded key, token, or password":
        r"(?i)(?:api[_-]?key|secret|token|passw(?:or)?d)\w*\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
}
SECRET_PATTERNS = {name: re.compile(pattern) for name, pattern in SECRET_PATTERNS.items()}


def collect(root, report=None, include=INCLUDE):
    """Return ({path in zip: file on disk}, problems). The report goes at the top level."""
    root, files, problems = Path(root), {}, []
    for name in include:
        path = root / name
        if path.is_file():
            files[name] = path
        elif path.is_dir():
            found = {
                p.relative_to(root).as_posix(): p for p in path.rglob("*")
                if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(root).parts)
                and not any(fnmatch.fnmatch(p.name, pattern) for pattern in SKIP_FILES)
            }
            found = {name: p for name, p in found.items() if not name.startswith(SKIP_PREFIXES)}
            if not found:
                problems.append(f"{name}/: contains no files")
            files.update(found)
        else:
            problems.append(f"{name}: missing")
    files.update({name: root / name for name in OPTIONAL if (root / name).is_file()})
    if report is None:
        problems.append("report: missing. Pass --report PATH (the assembled PDF or Word file)")
        return files, problems
    report = Path(report)
    magic = REPORT_MAGIC.get(report.suffix.lower())
    if not report.is_file():
        problems.append(f"report: {report} does not exist")
    elif magic is None:
        problems.append(f"report: {report.name} must be a PDF or Word file (.pdf, .docx, .doc)")
    elif not report.read_bytes().startswith(magic):
        problems.append(f"report: {report.name} is empty or is not really a {report.suffix.lower()} file")
    elif report.name in files:
        problems.append(f"report: {report.name} has the same name as another file in the zip")
    else:
        files[report.name] = report
    return files, problems


def check_paths(files, max_bytes):
    """Forbidden locations, secret-looking file names, and the size limit."""
    problems = []
    for name, path in sorted(files.items()):
        parts = name.split("/")
        if FORBIDDEN_DIRS.intersection(parts) or name.startswith(FORBIDDEN_PREFIXES):
            problems.append(f"{name}: downloads, caches, the environment, and .git must not be in the zip")
        if any(fnmatch.fnmatch(parts[-1], pattern) for pattern in SECRET_NAMES):
            problems.append(f"{name}: the file name looks like a secrets file")
        size = path.stat().st_size
        if size > max_bytes:
            problems.append(f"{name}: {size / 1e6:.1f} MB is over the {max_bytes / 1e6:g} MB limit "
                            "(large data and model files must not be in the zip)")
    return problems


def notebook_text(nb):
    """Cell sources and text outputs, without the base64 images (which trip key patterns by chance)."""
    chunks = []
    for cell in nb.get("cells", []):
        chunks.append("".join(cell.get("source", "")))
        for output in cell.get("outputs", []):
            chunks.append("".join(output.get("text", "")))
            chunks += ["".join(value) for kind, value in output.get("data", {}).items()
                       if kind.startswith("text/")]
            chunks += output.get("traceback", [])
    return "\n".join(chunks)


def check_secrets(files):
    """Search every text file for strings shaped like keys, tokens, or passwords."""
    problems = []
    for name, path in sorted(files.items()):
        try:
            text = path.read_text(encoding="utf-8")
            if name.endswith(".ipynb"):
                text = notebook_text(json.loads(text))
        except ValueError:  # binary (the report, figures) or a broken notebook, reported elsewhere
            continue
        for kind, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                where = "" if name.endswith(".ipynb") else f":{text.count(chr(10), 0, match.start()) + 1}"
                problems.append(f"{name}{where}: looks like a secret ({kind})")
    return problems


def check_requirements(path):
    """Every package line needs `name==version`. Comments and pip options (`--index-url`) are ignored."""
    lines = [line.split("#")[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    packages = [line for line in lines if line and not line.startswith("-")]
    problems = [f"{REQUIREMENTS}: '{line}' has no pinned version (use name==version)" for line in packages
                if not re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[^\]]+\])?\s*==\s*[A-Za-z0-9]", line)]
    return problems if packages else [f"{REQUIREMENTS}: lists no packages"]


def check_notebook(path):
    """Return (problems, warnings) for the restart-and-run-all, headings, and demo-cell items."""
    try:
        nb = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        return [f"{NOTEBOOK}: not valid notebook JSON ({error})"], []
    problems, warnings = [], []
    cells = [(c["cell_type"], "".join(c.get("source", "")), c) for c in nb.get("cells", [])]
    cells = [cell for cell in cells if cell[1].strip()]  # Jupyter never runs an empty cell
    code = [(number, cell) for number, (kind, _, cell) in enumerate(cells, 1) if kind == "code"]

    not_run = [number for number, cell in code if cell.get("execution_count") is None]
    if not_run:
        problems.append(f"{NOTEBOOK}: code cells not executed (cell {', '.join(map(str, not_run))}). "
                        "Restart the kernel and run all")
    counts = [cell.get("execution_count") for _, cell in code]
    if not not_run and counts != list(range(1, len(code) + 1)):
        problems.append(f"{NOTEBOOK}: execution counts are {counts}, not 1 to {len(code)} in order. "
                        "Restart the kernel and run all")
    for number, cell in code:
        for output in cell.get("outputs", []):
            if output.get("output_type") == "error":
                problems.append(f"{NOTEBOOK}: cell {number} saved an error ({output.get('ename', 'error')})")

    # One entry per heading line or code cell, in order: (level, heading text) or None for code.
    outline = []
    for kind, source, _ in cells:
        if kind == "code":
            outline.append(None)
        elif kind == "markdown":
            for match in re.finditer(r"^(#{1,6})[ \t]+(?:\d+[.)]?[ \t]+)?(.+?)[ \t#:.]*$", source, re.M):
                outline.append((len(match.group(1)), match.group(2).lower()))
    for required in REQUIRED_HEADINGS:
        starts = [i for i, entry in enumerate(outline)
                  if entry and re.match(re.escape(required.lower()) + r"\b", entry[1])]
        if not starts:
            problems.append(f"{NOTEBOOK}: no '{required}' heading")
            continue
        section = outline[starts[0] + 1:]
        end = next((i for i, entry in enumerate(section) if entry and entry[0] <= outline[starts[0]][0]),
                   len(section))
        if None not in section[:end]:
            warnings.append(f"{NOTEBOOK}: the '{required}' section has no code cell (still a stub?)")

    headings = [entry[1] for entry in outline if entry]
    ends_with_demo = bool(cells) and cells[-1][0] == "code" and (
        "demo" in cells[-1][1].lower() or (headings and "demo" in headings[-1]))
    if not ends_with_demo:
        problems.append(f"{NOTEBOOK}: does not end with a demo cell "
                        "(the last cell must be a code cell under a 'Demo' heading)")
    return problems, warnings


def run_checks(root=ROOT, report=None, max_mb=DEFAULT_MAX_MB, include=INCLUDE):
    """Collect the files and run every check. Returns (files, problems, warnings)."""
    files, problems = collect(root, report, include)
    warnings = []
    problems += check_paths(files, max_mb * 1e6)
    problems += check_secrets(files)
    if REQUIREMENTS in files:
        problems += check_requirements(files[REQUIREMENTS])
    if NOTEBOOK in files:
        notebook_problems, warnings = check_notebook(files[NOTEBOOK])
        problems += notebook_problems
    return files, problems, warnings


def write_zip(files, output):
    """Same files in, same bytes out: sorted entries, fixed timestamps and permissions."""
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system, info.external_attr = 3, 0o644 << 16  # same on Windows and Unix
            archive.writestr(info, files[name].read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--report", type=Path, help="the assembled report (PDF or Word)")
    parser.add_argument("--output", type=Path, help=f"zip to write (default: {DEFAULT_OUTPUT} in the repo root)")
    parser.add_argument("--check", action="store_true", help="run every check and list the files; write nothing")
    parser.add_argument("--max-mb", type=float, default=DEFAULT_MAX_MB, help="size limit per file (default: %(default)s)")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    files, problems, warnings = run_checks(args.root, args.report, args.max_mb)
    sizes = {name: path.stat().st_size for name, path in files.items()}
    for name in sorted(files):
        print(f"{sizes[name]:>10,}  {name}")
    print(f"{sum(sizes.values()):>10,}  bytes in {len(files)} files")
    for warning in warnings:
        print(f"WARNING {warning}")
    for problem in problems:
        print(f"FAIL    {problem}")
    if problems:
        print(f"\n{len(problems)} problem(s). No zip written.")
        return 1
    if args.check:
        print("\nAll checks passed. Nothing written (--check).")
        return 0
    output = args.output or args.root / DEFAULT_OUTPUT
    write_zip(files, output)
    print(f"\nAll checks passed. Wrote {output} ({output.stat().st_size:,} bytes).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
