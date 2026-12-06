# Nathan's tasks (Phase 1: data and infrastructure)

Team-wide plan: [WORK_BREAKDOWN.md](../WORK_BREAKDOWN.md).

## Done

- [x] Read the instructions handout, the proposal handout, the sample projects, and our proposal
- [x] Break the work down by person against the final-submission requirements
- [x] Repo scaffold: `routing/`, `tests/`, `scripts/`, `requirements.txt`, `.gitignore`, README
- [x] `routing/data.py`: download with checksums, leakage removal, validation split, few-example samples, near-duplicate finder, label-audit helpers
- [x] Freeze splits in `data/splits/splits_v1.json`
- [x] Notebook Setup and Data sections, executed with outputs saved; stubs for the other phases
- [x] Draft of report section 4 (`report/04_data.md`)
- [x] Blank label-audit sheets for two reviewers
- [x] Saved tuning results load on every platform (branch `fix/portable-fingerprints`, 2026-12-02)
- [x] `scripts/build_submission.py`: checks the submission checklist and builds the zip; tests in `tests/test_build_submission.py`

## Still to do (needs a person)

- [x] `data/audit/label_audit_reviewer_A.csv`: all 154 messages judged (141 correct, 10 ambiguous, 3 wrong). Drafted with an AI assistant; Nathan read the 13 flagged rows on 2026-12-02 and kept them all. Do not show the sheet to Kevin before he finishes sheet B.
- [x] Contributions section: says that an AI assistant drafted reviewer A's first pass (`report/11_contributions.md`)
- [x] Audit paragraph of `report/04_data.md` filled in from both sheets (94.8% agreement, kappa 0.70, 8 disagreements)
- [ ] The report says the 8 audit disagreements are reported as they stand, not reconciled. If Nathan and Kevin do discuss them, update section 4 and the Conclusion
- [ ] Confirm the teammate assignments in `WORK_BREAKDOWN.md` with the team
- [ ] Review Kevin's baseline code
- [x] Final report assembled (`python report/build.py` writes `report/final_report.pdf`); notebook restarted and run all; `python scripts/build_submission.py --report report/final_report.pdf --check` passes
- [ ] Each team member confirms their entry and the AI-use sentence in `report/11_contributions.md`
- [ ] Build the zip (`python scripts/build_submission.py --report report/final_report.pdf`) and upload it to Canvas

## Review

- The proposal's dataset statistics all reproduce (10,003 / 3,080 messages, 77 intents, 35 to 187 per intent, 7 shared texts under the proposal's rule).
- One deliberate change from the proposal: duplicate matching also ignores punctuation, so 26 training messages are removed for test leakage instead of 7. Reason and list are in the notebook.
- Final sizes: 7,982 training, 1,995 validation, 3,080 test, 5 x 770 few-example.
- Label audit, sheet A first pass: 13 of 154 labels flagged (8.4%). The 3 marked wrong are ids 5576, 4325, 9842. Several intents only fit by dataset convention (for example `get_physical_card` is used for card PIN questions); those are marked correct with a note.
- The team work breakdown also lives as a Claude Doc: https://claude.ai/artifact/BBnX2YqDVQKS5ZQnMSiWzj
- Verified by `python -m pytest` (11 checks) and by installing `requirements.txt` into a fresh environment in a clean copy of the repo and running the notebook end to end.
- Portable fingerprints (2026-12-02): `results/phase3/selection.json` was refused as stale on macOS, which stopped the notebook at the Phase 3 cell. Two causes: the splits fingerprint hashed raw file bytes (the saved value was the Windows CRLF form), and `transformers` was not pinned (saved 5.25.1, installed 5.25.0). Fix: `routing.data.splits_sha256()` folds CRLF to LF, `.gitattributes` keeps the splits file LF, `transformers==5.25.1` is pinned, and the stored fingerprint was migrated to the LF value. Mohandass's scores and choices are untouched. Checked: 23 tests pass, the notebook runs in a clean copy with 0 errors (it fails on unmodified `main`), and a CRLF copy of the splits file is accepted.
- Open for Mohandass: recomputing Phase 3 on this Mac gives 0.9172 to 0.9199 for full-data embedding logistic regression at `C=100` depending on thread settings (his saved value is 0.9179), which straddles `C=10` at 0.9185. The frozen choice (`C=10`) stands, but the report should not present that margin as meaningful.
- Open for Kevin: after this merges, `routing/baselines.py` should call `splits_sha256()` instead of hashing the file bytes itself.
- Final submission (2026-12-06): wrote report sections 1, 2, 7, 10, Contributions, and References, and edited the teammates' drafts of 3, 5, 6, 8, and 9 into final form (no "to do" or "pending" notes left). The ablation now has test-set rows next to the full approach. The notebook gained the baselines' validation cell, the success-target check, the efficiency table, the test-set ablation, and the error-analysis examples, and was re-run top to bottom (27 code cells, 0 errors). The test evaluation was not re-run.
- Checked: 112 tests pass; `--check` passes with 38 files, 8.3 MB unpacked (zip about 0.95 MB); every number in the report was matched against the notebook's output, and sentences that used derived numbers were reworded to quote printed ones.
- Stated in the report and worth a second look by the team: the cost figure uses an assumed $0.10 per machine-hour; timings were taken under Python 3.14.7 on one laptop; the test set was scored in two runs (the nearest-neighbor rows were added after a code review, with nothing re-tuned).
