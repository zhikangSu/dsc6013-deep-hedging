"""Assemble the submission package in submission/ from the committed state of the repository.

    python scripts/make_submission.py [--with-data]

Writes
    DSC6013_Group8_Report.pdf / .docx    the written report (cover page with abstract, main body, references, Appendix A
                                         tables and figures, Appendix B source code); the PDF is the reference layout
    DSC6013_Group8_Slides.pdf            the presentation as given (English, without the backup slides)
    DSC6013_Group8_Code.zip              the replication code only: the files of Appendix B of the report, the package's
                                         __init__ files, the GPU job launcher, the environment files and a README with
                                         the reproduction guide (docs/README_code_package.md); no report or slide tooling
    DSC6013_Group8_Data.zip              only with --with-data: data/ (hourly Deribit snapshots, hedging episodes, S&P 500
                                         prices; data/README.md). By default the data are not packed: they come from
                                         Tardis.dev and Yahoo Finance and are in the public repository
    DSC6013_Group8_Results.zip           results/: every result file the report and the slides are built from
    README.txt                           what each file is and how to put the project back together

All archives contain the top-level folder deep-hedging-project/, so extracting them into one directory restores
the repository layout. Only files tracked by git are packed; uncommitted changes are refused.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from appendix_code import code_files  # noqa: E402

# Besides the files of Appendix B, the code archive needs these to install and run.
CODE_EXTRA = ["scripts/launch.py", "pyproject.toml", "requirements.lock.txt"]
CODE_README = "docs/README_code_package.md"          # becomes README.md of the code archive
SLIDES = "slides/deck_en_main.pdf"                   # python scripts/deck/export_pdf.py --lang en --no_backup --out slides/deck_en_main.pdf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "submission")
TOP = "deep-hedging-project"
PREFIX = "DSC6013_Group8"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def pack(name: str, files: list[str], renamed: dict[str, str] | None = None) -> str:
    """files are stored under their own path; renamed maps a stored path to its source file."""
    path = os.path.join(OUT, name)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(os.path.join(ROOT, f), arcname=f"{TOP}/{f}")
        for arc, src in (renamed or {}).items():
            z.write(os.path.join(ROOT, src), arcname=f"{TOP}/{arc}")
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
    # remove only the files this script writes; anything else in submission/ (e.g. an extracted copy) is left alone
    for name in ("Report.pdf", "Report.docx", "Slides.pdf", "Code.zip", "Data.zip", "Results.zip"):
        if os.path.isfile(os.path.join(OUT, f"{PREFIX}_{name}")):
            os.remove(os.path.join(OUT, f"{PREFIX}_{name}"))
    if os.path.isfile(os.path.join(OUT, "README.txt")):
        os.remove(os.path.join(OUT, "README.txt"))
    copies = {"report/report.pdf": f"{PREFIX}_Report.pdf", "report/report.docx": f"{PREFIX}_Report.docx", SLIDES: f"{PREFIX}_Slides.pdf"}
    for src, dst in copies.items():
        shutil.copy2(os.path.join(ROOT, src), os.path.join(OUT, dst))
    code = sorted({os.path.relpath(f, ROOT) for f in code_files(ROOT)}
                  | {f for f in files if f.startswith("deephedge/") and f.endswith("__init__.py")} | set(CODE_EXTRA))
    untracked = [f for f in code + [CODE_README] if f not in files]
    if untracked:
        raise SystemExit("not tracked by git: " + ", ".join(untracked))
    pack(f"{PREFIX}_Code.zip", code, {"README.md": CODE_README})
    with_data = "--with-data" in sys.argv[1:]
    if with_data:
        pack(f"{PREFIX}_Data.zip", [f for f in files if f.startswith("data/")])
    pack(f"{PREFIX}_Results.zip", [f for f in files if f.startswith("results/")])
    n_code = len(code_files(ROOT))
    rows = []
    for name in sorted(n for n in os.listdir(OUT) if n.startswith(PREFIX) and os.path.isfile(os.path.join(OUT, n))):
        p = os.path.join(OUT, name)
        rows.append(f"{name:34s} {os.path.getsize(p) / 1e6:8.1f} MB   sha256 {sha256(p)[:16]}")
    data_entry = (f"""{PREFIX}_Data.zip      Experimental data: hourly Deribit Bitcoin option snapshots for 75 days, the hedging episodes
                              built from them (with and without entry filters), S&P 500 daily prices. See data/README.md.
""" if with_data else "")
    data_note = ("The input data are in DSC6013_Group8_Data.zip (data/, described in data/README.md)." if with_data else
                 """The input data are not attached; we downloaded them from public sources. Bitcoin options: the Deribit option
chain on the first day of each month, January 2020 to July 2026 (75 days), free files from Tardis.dev
(https://docs.tardis.dev/downloadable-csv-files); scripts/tardis_download.sh downloads them and
scripts/build_btc_episodes.py turns them into hourly snapshots and hedging episodes. S&P 500: daily index levels
from Yahoo Finance (ticker ^GSPC, via the yfinance package), used only in Appendix A.4. The processed files (data/,
described in data/README.md) are in the public repository https://github.com/zhikangSu/dsc6013-deep-hedging; copy
its data/ folder next to the extracted code, or work in a clone of the repository. The simulation experiments
generate their own data.""")
    readme = f"""DSC 6013 Final Project, Group 8 (Su Zhikang, Luo Yincheng)
Deep Hedging: Replication and Evidence from Bitcoin Options
Package built from commit {commit} of the project repository (https://github.com/zhikangSu/dsc6013-deep-hedging, public).

FILES
{chr(10).join(rows)}

{PREFIX}_Report.pdf    The written report: cover page with the abstract, main body (Sections 1-5), references,
                              Appendix A (supplementary tables and figures) and Appendix B (the code that produces the
                              results: {n_code} files in six groups, the core implementation first, with an index). The PDF
                              is the reference layout; the .docx has the same content.
{PREFIX}_Slides.pdf    The presentation of 24 November 2026 as given (English, without the backup slides; one page
                              per slide in its final state).
{PREFIX}_Code.zip      The replication code ({len(code)} files): the Python package deephedge/, experiments/,
                              scripts/ (simulation and real-data experiments, diagnostics), tests/, the environment
                              files and README.md with the reproduction guide and a map from the report's tables to
                              the result folders.
{data_entry}{PREFIX}_Results.zip   Every result file (metrics, paired comparisons, logs, trained model weights) from which the
                              report's tables and figures are generated.

DATA
{data_note}

HOW TO USE
Extract the .zip files into the same directory; together they form the folder deep-hedging-project/.
README.md, section "How to reproduce", gives the commands in three levels: environment and tests (5 minutes),
the real-data experiments on a laptop CPU (1.5 minutes to re-evaluate the saved models, 20 minutes to retrain),
and the simulation experiments (30 minutes for one run on a laptop CPU; GPU for all runs). Python 3.12; the
environment is pinned in requirements.lock.txt.
"""
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(readme)
    print(readme)


if __name__ == "__main__":
    main()
