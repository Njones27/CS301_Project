"""scripts/build_submission.py on small temporary trees: every refusal, and one good build.

This file ships in the zip and is scanned like any other, so the fake secrets below are
assembled from pieces and never appear whole in the source.
"""
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_submission.py"
spec = importlib.util.spec_from_file_location("build_submission", SCRIPT)
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)

EXPECTED = [
    "README.md", "banking77_routing.ipynb", "data/audit/intents.txt", "data/splits/splits_v1.json",
    "demo.py", "report.pdf", "requirements.txt", "results/phase3/selection.json",
    "routing/__init__.py", "scripts/run_notebook.py", "tests/test_data.py",
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(source, count, outputs=None):
    stream = [{"output_type": "stream", "name": "stdout", "text": "ok\n"}]
    return {"cell_type": "code", "metadata": {}, "source": source, "execution_count": count,
            "outputs": stream if outputs is None else outputs}


def good_cells():
    cells = [md("# Routing Customer Messages with Few Examples")]
    for count, heading in enumerate(bs.REQUIRED_HEADINGS, 1):
        cells += [md(f"## {heading}"), code(f"print({count})", count)]
    return cells + [md("## Demo"), code("route(['a new message', 'another one'])", len(cells) // 2 + 1)]


def write_notebook(root, cells):
    notebook = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (root / bs.NOTEBOOK).write_text(json.dumps(notebook), encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    """A tree that passes every check, plus the junk a real checkout has lying around."""
    root = tmp_path / "repo"
    texts = {
        "README.md": "# Project\n",
        "requirements.txt": "# Python 3.12\nnumpy==2.5.5\npandas==3.1.2  # frames\n\nsentence-transformers==6.3.0\n",
        "demo.py": "print('demo')\n",
        "routing/__init__.py": "",
        "data/splits/splits_v1.json": "{}",
        "data/audit/intents.txt": "card_arrival\n",
        "results/phase3/selection.json": "{}",
        "scripts/run_notebook.py": "print('run')\n",
        "tests/test_data.py": "def test_nothing():\n    pass\n",
        # Never wanted: skipped while collecting, or outside what is collected.
        "routing/__pycache__/data.cpython-312.pyc": "junk",
        "routing/.DS_Store": "junk",
        "results/phase3/reruns/run-abc123/selection.json": "{}",
        ".ipynb_checkpoints/banking77_routing-checkpoint.ipynb": "{}",
        "data/raw/train.csv": "text,category\n",
        "data/cache/embeddings.npy": "junk",
        ".venv/pyvenv.cfg": "home = /usr/bin\n",
        "WORK_BREAKDOWN.md": "# Plan\n",
    }
    for name, text in texts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    write_notebook(root, good_cells())
    (root / "report.pdf").write_bytes(b"%PDF-1.7\nour report\n")
    return root


def run(repo, capsys, *extra, report="report.pdf"):
    """Run the command line on the fixture tree. Returns (exit code, printed text)."""
    argv = ["--root", str(repo), *extra]
    if report:
        argv += ["--report", str(repo / report)]
    status = bs.main(argv)
    return status, capsys.readouterr().out


def refused(repo, capsys, *extra, report="report.pdf"):
    """Assert the build is refused and nothing is written; return the FAIL lines."""
    status, out = run(repo, capsys, *extra, report=report)
    assert status == 1
    assert not (repo / bs.DEFAULT_OUTPUT).exists()
    return [line for line in out.splitlines() if line.startswith("FAIL")]


def edit_notebook(repo, change):
    cells = good_cells()
    change(cells)
    write_notebook(repo, cells)


# --- a good build ---------------------------------------------------------------------------

def test_good_tree_builds_the_expected_zip(repo, capsys):
    status, out = run(repo, capsys)
    assert status == 0, out
    with zipfile.ZipFile(repo / bs.DEFAULT_OUTPUT) as archive:
        assert archive.namelist() == EXPECTED  # sorted; no caches, downloads, or planning files
        assert archive.read("report.pdf") == (repo / "report.pdf").read_bytes()
        assert archive.testzip() is None


def test_top_level_evaluation_script_goes_in_when_present(repo, capsys):
    (repo / "run_evaluation.py").write_text("print('evaluate')\n", encoding="utf-8")
    status, out = run(repo, capsys)
    assert status == 0, out
    with zipfile.ZipFile(repo / bs.DEFAULT_OUTPUT) as archive:
        assert archive.namelist() == sorted(EXPECTED + ["run_evaluation.py"])


def test_zip_bytes_do_not_depend_on_when_it_is_built(repo, capsys, tmp_path):
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert run(repo, capsys, "--output", str(first))[0] == 0
    (repo / "README.md").touch()  # a new modification time must not change the archive
    assert run(repo, capsys, "--output", str(second))[0] == 0
    assert first.read_bytes() == second.read_bytes()
    assert not (repo / bs.DEFAULT_OUTPUT).exists()


def test_check_mode_lists_files_and_writes_nothing(repo, capsys):
    status, out = run(repo, capsys, "--check")
    assert status == 0, out
    assert all(name in out for name in EXPECTED)
    assert f"bytes in {len(EXPECTED)} files" in out
    assert not list(repo.glob("*.zip"))


def test_check_mode_fails_when_a_check_fails(repo, capsys):
    (repo / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    assert run(repo, capsys, "--check")[0] == 1


def test_word_report_and_report_outside_the_repo(repo, capsys, tmp_path):
    report = tmp_path / "Final Report.docx"
    report.write_bytes(b"PK\x03\x04 word file")
    assert bs.main(["--root", str(repo), "--report", str(report)]) == 0
    with zipfile.ZipFile(repo / bs.DEFAULT_OUTPUT) as archive:
        assert "Final Report.docx" in archive.namelist()


# --- refusals: report -----------------------------------------------------------------------

def test_refuses_without_a_report(repo, capsys):
    assert any("report: missing" in line for line in refused(repo, capsys, report=None))


def test_refuses_when_the_report_file_does_not_exist(repo, capsys):
    assert any("does not exist" in line for line in refused(repo, capsys, report="final.pdf"))


def test_refuses_a_report_that_is_not_pdf_or_word(repo, capsys):
    (repo / "report.md").write_text("# Report\n", encoding="utf-8")
    assert any("must be a PDF or Word file" in line for line in refused(repo, capsys, report="report.md"))


def test_refuses_an_empty_or_mislabeled_report(repo, capsys):
    (repo / "report.pdf").write_bytes(b"")
    assert any("is empty or is not really" in line for line in refused(repo, capsys))


# --- refusals: notebook ---------------------------------------------------------------------

def test_refuses_a_code_cell_that_was_not_executed(repo, capsys):
    edit_notebook(repo, lambda cells: cells[4].update(execution_count=None, outputs=[]))
    assert any("not executed (cell 5)" in line for line in refused(repo, capsys))


def test_refuses_a_saved_error_output(repo, capsys):
    error = {"output_type": "error", "ename": "KeyError", "evalue": "'label'", "traceback": []}
    edit_notebook(repo, lambda cells: cells[4]["outputs"].append(error))
    assert any("cell 5 saved an error (KeyError)" in line for line in refused(repo, capsys))


@pytest.mark.parametrize("counts", [
    [2, 1, 3, 4, 5, 6, 7],        # run out of order
    [1, 2, 3, 4, 5, 6, 9],        # a cell was re-run after the others
    [11, 12, 13, 14, 15, 16, 17],  # run in order, but not after a restart
])
def test_refuses_execution_counts_that_are_not_one_to_n(repo, capsys, counts):
    def renumber(cells):
        for cell, count in zip([c for c in cells if c["cell_type"] == "code"], counts, strict=True):
            cell["execution_count"] = count
    edit_notebook(repo, renumber)
    assert any("not 1 to 7 in order" in line for line in refused(repo, capsys))


@pytest.mark.parametrize("heading", bs.REQUIRED_HEADINGS)
def test_refuses_a_missing_heading(repo, capsys, heading):
    def rename(cells):
        cell = next(c for c in cells if c["source"] == f"## {heading}")
        cell["source"] = "## Something else"
    edit_notebook(repo, rename)
    assert refused(repo, capsys) == [f"FAIL    {bs.NOTEBOOK}: no '{heading}' heading"]


def test_headings_may_be_numbered_nested_or_qualified(repo, capsys):
    def restyle(cells):
        cells[1]["source"] = "## 4. Data\n\nWhere it comes from."
        cells[3]["source"] = "### Methods (baselines)"
        cells[5]["source"] = "## EVALUATION METRICS ##"
    edit_notebook(repo, restyle)
    assert run(repo, capsys, "--check")[0] == 0


def test_refuses_when_the_last_cell_is_not_a_demo(repo, capsys):
    edit_notebook(repo, lambda cells: cells.append(md("## Appendix\n\nNotes.")))
    assert any("does not end with a demo cell" in line for line in refused(repo, capsys))
    edit_notebook(repo, lambda cells: cells.__delitem__(slice(-2, None)))  # ends on Error analysis
    assert any("does not end with a demo cell" in line for line in refused(repo, capsys))


def test_refuses_a_notebook_that_is_not_json(repo, capsys):
    (repo / bs.NOTEBOOK).write_text("not a notebook", encoding="utf-8")
    assert any("not valid notebook JSON" in line for line in refused(repo, capsys))


def test_stub_section_is_a_warning_not_a_refusal(repo, capsys):
    def empty_results(cells):
        del cells[8]  # the code cell under "## Results"
        for count, cell in enumerate([c for c in cells if c["cell_type"] == "code"], 1):
            cell["execution_count"] = count
    edit_notebook(repo, empty_results)
    status, out = run(repo, capsys, "--check")
    assert status == 0
    assert "WARNING banking77_routing.ipynb: the 'Results' section has no code cell" in out


# --- refusals: requirements, size, forbidden places, secrets ----------------------------------

@pytest.mark.parametrize("line", ["numpy", "pandas>=2.0", "torch~=2.15", "scikit-learn<=1.9.1"])
def test_refuses_an_unpinned_requirement(repo, capsys, line):
    (repo / "requirements.txt").write_text(f"numpy==2.5.5\n{line}\n", encoding="utf-8")
    assert refused(repo, capsys) == [f"FAIL    requirements.txt: '{line}' has no pinned version (use name==version)"]


def test_refuses_requirements_with_no_packages(repo, capsys):
    (repo / "requirements.txt").write_text("# nothing yet\n", encoding="utf-8")
    assert any("lists no packages" in line for line in refused(repo, capsys))


def test_refuses_a_file_over_the_size_limit(repo, capsys):
    (repo / "results/predictions.bin").write_bytes(b"\0" * 6_000_000)
    failures = refused(repo, capsys)
    assert len(failures) == 1 and "results/predictions.bin: 6.0 MB is over the 5 MB limit" in failures[0]
    assert run(repo, capsys, "--check", "--max-mb", "10")[0] == 0  # the limit can be raised
    assert any("README.md" in line for line in refused(repo, capsys, "--max-mb", "0.000001"))


@pytest.mark.parametrize("name", [
    "data/raw/train.csv", "data/cache/embeddings.npy", ".venv/pyvenv.cfg", ".git/config",
    "routing/__pycache__/data.cpython-312.pyc",
])
def test_refuses_files_from_forbidden_places(repo, name):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")
    assert bs.check_paths({name: path}, max_bytes=5e6) == [
        f"{name}: downloads, caches, the environment, and .git must not be in the zip"]


def test_widening_the_include_list_cannot_pull_in_downloads(repo):
    files, problems, _ = bs.run_checks(repo, repo / "report.pdf", include=bs.INCLUDE + ("data",))
    assert sorted(p.split(":")[0] for p in problems) == ["data/cache/embeddings.npy", "data/raw/train.csv"]


def test_refuses_when_a_listed_item_is_missing(repo, capsys):
    (repo / "requirements.txt").unlink()
    (repo / "data/splits/splits_v1.json").unlink()
    assert refused(repo, capsys) == ["FAIL    requirements.txt: missing", "FAIL    data/splits/: contains no files"]


FAKE_SECRETS = {
    "sk-": "client = Client('" + "sk-" + "ant-api03-" + "a1B2" * 8 + "')",
    "AWS": "key_id = '" + "AKIA" + "ABCDEFGHIJKLMNOP" + "'",
    "GitHub": "# " + "ghp_" + "a1B2c3D4" * 5,
    "Hugging Face": "login('" + "hf_" + "aBcDeFgH" * 5 + "')",
    "Google": "AIza" + "a-B_c1D" * 5,
    "Slack": "xoxb" + "-1234567890-abcdefghij",
    "private key": "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----",
    "hard-coded": "OPENAI_API_" + "KEY = " + '"abcd1234efgh"',
    "hard-coded ": "pass" + "word: " + "'hunter2hunter2'",
}


@pytest.mark.parametrize("kind", FAKE_SECRETS)
def test_refuses_a_secret_in_a_text_file(repo, capsys, kind):
    (repo / "routing/client.py").write_text("import os\n\n" + FAKE_SECRETS[kind] + "\n", encoding="utf-8")
    failures = refused(repo, capsys)
    assert len(failures) == 1 and failures[0].startswith("FAIL    routing/client.py:3: looks like a secret")
    assert kind.strip() in failures[0]
    assert FAKE_SECRETS[kind] not in failures[0]  # the message must not repeat the secret


def test_refuses_a_secret_in_notebook_source_or_output(repo, capsys):
    edit_notebook(repo, lambda cells: cells[2].update(source=FAKE_SECRETS["hard-coded"]))
    assert any("banking77_routing.ipynb: looks like a secret" in line for line in refused(repo, capsys))
    leaked = [{"output_type": "stream", "name": "stdout", "text": [FAKE_SECRETS["Hugging Face"] + "\n"]}]
    edit_notebook(repo, lambda cells: cells[2].update(outputs=leaked))
    assert any("banking77_routing.ipynb: looks like a secret" in line for line in refused(repo, capsys))


def test_reading_a_key_from_the_environment_is_not_a_secret(repo, capsys):
    source = "import os\ntoken = os.environ.get('HF_" + "TOKEN')\npassword_reset = 'an intent name'\n"
    (repo / "routing/client.py").write_text(source, encoding="utf-8")
    edit_notebook(repo, lambda cells: cells[2]["outputs"].append(
        {"output_type": "display_data", "metadata": {}, "data": {"image/png": "AIza" + "A" * 40}}))
    assert run(repo, capsys, "--check")[0] == 0


@pytest.mark.parametrize("name", [".env", ".env.local", "id_rsa", "server.pem", "credentials.json"])
def test_refuses_a_secrets_file_by_name(repo, capsys, name):
    (repo / "routing" / name).write_text("x\n", encoding="utf-8")
    assert refused(repo, capsys) == [f"FAIL    routing/{name}: the file name looks like a secrets file"]


def test_every_problem_is_reported_at_once(repo, capsys):
    (repo / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    edit_notebook(repo, lambda cells: cells[4].update(execution_count=None))
    assert len(refused(repo, capsys, report=None)) == 3
