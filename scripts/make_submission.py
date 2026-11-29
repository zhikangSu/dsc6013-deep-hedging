"""Assemble the submission package in submission/ from the committed state of the repository.

    python scripts/make_submission.py

Writes
    DSC6013_Group8_Report.pdf / .docx    the written report (cover page with abstract, main body, references, Appendix A
                                         tables and figures, Appendix B source code); the PDF is the reference layout
    DSC6013_Group8_Slides.pdf            the presentation (English; the Chinese PDF and the HTML deck are in the code archive)
    DSC6013_Group8_Code.zip              every tracked file except data/ and results/: source code, configurations, tests,
                                         report and slide sources, documentation, README with the reproduction guide
    DSC6013_Group8_Data.zip              data/: hourly Deribit snapshots, hedging episodes, S&P 500 prices (data/README.md)
    DSC6013_Group8_Results.zip           results/: every result file the report and the slides are built from
    README.txt                           what each file is and how to put the project back together

All archives contain the top-level folder deep-hedging-project/, so extracting them into one directory restores
the repository layout. Only files tracked by git are packed; uncommitted changes are refused.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from appendix_code import code_files  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "submission")
TOP = "deep-hedging-project"
PREFIX = "DSC6013_Group8"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def pack(name: str, files: list[str]) -> str:
    path = os.path.join(OUT, name)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(os.path.join(ROOT, f), arcname=f"{TOP}/{f}")
    return path


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    dirty = [l for l in git("status", "--porcelain").splitlines() if not l.endswith("submission/")]
    if dirty:
        raise SystemExit("commit or stash these changes first:\n" + "\n".join(dirty))
    commit = git("rev-parse", "--short", "HEAD").strip()
    files = [f for f in git("ls-files", "-z").split("\0") if f]          # -z: paths with non-ASCII characters unquoted
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    copies = {"report/report.pdf": f"{PREFIX}_Report.pdf", "report/report.docx": f"{PREFIX}_Report.docx", "slides/deck_en.pdf": f"{PREFIX}_Slides.pdf"}
    for src, dst in copies.items():
        shutil.copy2(os.path.join(ROOT, src), os.path.join(OUT, dst))
    groups = {f"{PREFIX}_Code.zip": [f for f in files if not f.startswith(("data/", "results/"))],
              f"{PREFIX}_Data.zip": [f for f in files if f.startswith("data/")],
              f"{PREFIX}_Results.zip": [f for f in files if f.startswith("results/")]}
    for name, fs in groups.items():
        pack(name, fs)
    n_code = len(code_files(ROOT))
    words = re.search(r"Word count: ([\d,]+)", open(os.path.join(ROOT, "report", "report.md"), encoding="utf-8").read()).group(1)
    rows = []
    for name in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, name)
        rows.append(f"{name:34s} {os.path.getsize(p) / 1e6:8.1f} MB   sha256 {sha256(p)[:16]}")
    readme = f"""DSC 6013 Final Project, Group 8 (Su Zhikang, Luo Yincheng)
Deep Hedging: A Replication and Three Findings on Simulated Benchmarks and Real Bitcoin Options
Package built from commit {commit} of the project repository.

FILES
{chr(10).join(rows)}

{PREFIX}_Report.pdf    The written report. Abstract and main body (Sections 1-5, including headings, tables and
                              captions): {words} words; references and appendices excluded. Appendix A holds the
                              supplementary tables and figures, Appendix B the code that produces the results ({n_code}
                              files in six groups, with an index). The PDF is the reference layout; the .docx has the
                              same content.
{PREFIX}_Slides.pdf    The presentation of 24 November 2026 (English; one page per slide in its final state).
{PREFIX}_Code.zip      Source code (Python package deephedge/, scripts/, tests/, experiments/), report and slide
                              sources, documentation, README.md.
{PREFIX}_Data.zip      Experimental data: hourly Deribit Bitcoin option snapshots for 75 days, the hedging episodes
                              built from them (with and without entry filters), S&P 500 daily prices. See data/README.md.
{PREFIX}_Results.zip   Every result file (metrics, paired comparisons, logs, trained model weights) from which the
                              report's tables and figures are generated.

HOW TO USE
Extract the three .zip files into the same directory; together they form the folder deep-hedging-project/.
README.md, section "How to reproduce", gives the commands in five levels: environment and tests (5 minutes),
regenerating every number in the report from the saved results (10 seconds), the real-data experiments on a
laptop CPU (1.5 minutes to re-evaluate, 20 minutes to retrain), the simulation experiments (30 minutes for one
run on a laptop CPU; GPU for all runs) and the documents. Python 3.12; the environment is pinned in
requirements.lock.txt.
"""
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(readme)


if __name__ == "__main__":
    main()
