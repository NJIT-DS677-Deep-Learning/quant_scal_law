"""Build report/report.pdf from report/report.md.

    python scripts/build_report.py [--pages DIR]

Route: pandoc (from the pip package pypandoc_binary) turns the Markdown into one HTML file with
the figures embedded and report/report.css applied; a Chromium-based browser (Google Chrome or
Microsoft Edge, found on Linux or, under WSL, on Windows) prints that file to PDF. No LaTeX is
needed. With --pages, every page of the PDF is also rendered to PNG in DIR for checking
(requires the pip package pypdfium2).

Extra libraries, not in requirements.txt:  pip install pypandoc_binary pypdfium2
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import pypandoc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "report.md"
CSS = ROOT / "report" / "report.css"
PDF = ROOT / "report" / "report.pdf"
BROWSERS = ["google-chrome", "chromium", "chromium-browser", "microsoft-edge",
            "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
            "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"]


def browser():
    for b in BROWSERS:
        if shutil.which(b) or Path(b).exists():
            return b
    raise SystemExit("no Chrome or Edge found")


def native(path, exe):
    """Path as the browser sees it (Windows path when the browser is a Windows program)."""
    if exe.endswith(".exe"):
        return subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
    return str(path)


def build():
    exe = browser()
    with tempfile.TemporaryDirectory(dir=ROOT / "report") as tmp:
        html = Path(tmp) / "report.html"
        pypandoc.convert_file(str(SRC), "html5", outputfile=str(html), extra_args=[
            "--standalone", "--embed-resources", f"--css={CSS}", f"--resource-path={SRC.parent}",
            "--metadata=pagetitle:Quantization and compute-optimal model size"])
        PDF.unlink(missing_ok=True)
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={native(PDF, exe)}", native(html, exe)],
                       check=True, capture_output=True, timeout=180)
    if not PDF.exists():
        raise SystemExit("the browser wrote no PDF")
    return PDF


def render_pages(pdf, out):
    import pypdfium2
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    doc = pypdfium2.PdfDocument(str(pdf))
    for i, page in enumerate(doc, start=1):
        page.render(scale=1.5).to_pil().save(out / f"page_{i:02d}.png")
    return len(doc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pages", help="folder for PNG renderings of every page")
    args = ap.parse_args()
    pdf = build()
    print(f"wrote {pdf}")
    if args.pages:
        print(f"rendered {render_pages(pdf, args.pages)} pages into {args.pages}")


if __name__ == "__main__":
    main()
