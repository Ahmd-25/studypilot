"""Build the final report PDF from docs/REPORT.md.

    python scripts/make_report.py

Markdown -> DOCX with pandoc -> PDF with LibreOffice. Both are available in the
lab machines; if not, the DOCX alone is still a valid deliverable.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "REPORT.md"
OUT_DOCX = ROOT / "docs" / "StudyPilot_Report.docx"
OUT_PDF = ROOT / "docs" / "StudyPilot_Report.pdf"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> int:
    if not shutil.which("pandoc"):
        print("pandoc not found", file=sys.stderr)
        return 1
    run([
        "pandoc", str(SRC), "-o", str(OUT_DOCX),
        "--resource-path", str(ROOT / "docs"),
        "-V", "lang=en",
    ])
    if shutil.which("soffice"):
        run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(ROOT / "docs"), str(OUT_DOCX)])
        print(f"PDF: {OUT_PDF}")
    else:
        print("soffice not found - DOCX only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
