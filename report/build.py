"""Assemble the report sections into one file for the submission.

    python report/build.py

Joins `report/NN_*.md` in order, checks the structure the course handout asks for, and writes
`report/final_report.html`. If Chrome, Chromium, or Edge is installed it also prints that page
to `report/final_report.pdf`; otherwise open the HTML in any browser and print it to PDF.
Pass the PDF to `scripts/build_submission.py --report`.

The handout's structure is checked before anything is written: a title, then sections 1 to 10
in order, then Contributions and References, and an abstract of at most 150 words.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parent
HTML, PDF = REPORT / "final_report.html", REPORT / "final_report.pdf"
HEADINGS = ("1. Abstract", "2. Introduction", "3. Related work", "4. Data", "5. Methods",
            "6. Evaluation metrics", "7. Results", "8. Ablation study", "9. Error analysis",
            "10. Conclusion", "Contributions", "References")
ABSTRACT_WORDS = 150
BROWSERS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "google-chrome", "chromium", "chromium-browser", "msedge",
)
STYLE = """
@page { size: Letter; margin: 1in; }
body { font: 11pt/1.45 Georgia, "Times New Roman", serif; color: #111; max-width: 6.5in; margin: 0 auto; }
h1 { font-size: 20pt; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; }
h3 { font-size: 12pt; margin: 14pt 0 4pt; }
h4 { font-size: 11pt; margin: 12pt 0 4pt; }
h1, h2, h3, h4 { break-after: avoid; }
p, li { margin: 0 0 7pt; }
code { font: 9.5pt Menlo, Consolas, monospace; }
table { border-collapse: collapse; margin: 8pt 0 12pt; font-size: 9.5pt; break-inside: avoid; }
th, td { border: 1px solid #999; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { background: #eee; }
img { max-width: 100%; break-inside: avoid; }
a { color: inherit; word-break: break-all; }
"""


def sections():
    return sorted(REPORT.glob("[0-9][0-9]_*.md"))


def problems(text):
    """What the handout requires of the report's structure, as a list of failures."""
    found, lines = [], text.splitlines()
    if not lines or not lines[0].startswith("# "):
        found.append("the report must start with its title as a '# ' heading")
    names = ("Mohandass Kannan", "Nathan Jones", "Kevin Nguyen", "Artie Reginelli")
    head = text.split("\n## ", 1)[0]
    found += [f"team member missing under the title: {name}" for name in names if name not in head]
    seen = [line[3:].strip() for line in lines if line.startswith("## ")]
    if seen != list(HEADINGS):
        found.append(f"'## ' headings must be exactly {list(HEADINGS)}, in that order; found {seen}")
    abstract = re.search(r"^## 1\. Abstract\n(.*?)(?=^## )", text, flags=re.S | re.M)
    if abstract and len(abstract.group(1).split()) > ABSTRACT_WORDS:
        found.append(f"the abstract has {len(abstract.group(1).split())} words; the limit is {ABSTRACT_WORDS}")
    found += [f"leftover marker: {marker}" for marker in ("[pending", "(draft") if marker in text]
    return found


def to_html(text):
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        sys.exit("markdown-it-py is needed: pip install markdown-it-py")
    body = MarkdownIt("commonmark").enable("table").render(text)
    # Let long names such as `top_up_by_bank_transfer_charge` wrap at underscores, so a table
    # with several intent columns fits the page width.
    body = re.sub(r"<code>([^<]*)</code>", lambda m: f"<code>{m[1].replace('_', '_<wbr>')}</code>", body)
    title = text.splitlines()[0][2:].strip()
    return (f"<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>{title}</title>"
            f"<style>{STYLE}</style></head>\n<body>\n{body}</body></html>\n")


def browser():
    for candidate in BROWSERS:
        path = candidate if Path(candidate).is_file() else shutil.which(candidate)
        if path:
            return path
    return None


def main():
    text = "\n\n".join(path.read_text(encoding="utf-8").strip() for path in sections()) + "\n"
    found = problems(text)
    if found:
        for problem in found:
            print(f"FAIL    {problem}")
        return 1
    HTML.write_text(to_html(text), encoding="utf-8")
    print(f"Wrote {HTML.relative_to(REPORT.parent)} from {len(sections())} section files.")
    chrome = browser()
    if chrome is None:
        print("No Chrome, Chromium, or Edge found. Open the HTML in a browser and print it to PDF.")
        return 0
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, capture_output=True)
    print(f"Wrote {PDF.relative_to(REPORT.parent)} ({PDF.stat().st_size / 1e3:.0f} KB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
