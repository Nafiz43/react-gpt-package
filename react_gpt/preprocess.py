"""Batch PDF -> cleaned, numbered Markdown (1.md, 2.md, ...), resumable.

    python -m react_gpt.preprocess PAPERS_DIR OUT_DIR [--no-skip] [--debug]

Finds PDFs in all sub-folders. `_index.json` in OUT_DIR maps each PDF (relative path)
to its number, so numbers stay stable across runs. Each file starts with a header
(title, publication year, source file), then the cleaned text from
react_gpt.text.postprocess (references and other trailing sections cut).
Scanned PDFs go through the same OCR fallback as `react-gpt run` (macOS).
Requires: pip install "react-gpt[pdf]".
"""
import argparse
import json
import logging
import re
import sys
from pathlib import Path

from .corpus import ocr_pdf, pdf_title
from .storage import write_text
from .text import extract_year_from_text, postprocess

log = logging.getLogger(__name__)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def pdf_to_markdown(path):
    """Cleaned Markdown with a title/year/source header, or None if the PDF is unusable."""
    try:
        import pymupdf
        import pymupdf4llm
    except ImportError as exc:
        raise RuntimeError('PDF input requires: pip install "react-gpt[pdf]"') from exc
    path = Path(path)
    try:
        with pymupdf.open(path) as doc:
            if doc.is_encrypted:
                log.warning("Skipping encrypted PDF: %s", path.name)
                return None
            meta = doc.metadata or {}
            title = pdf_title(doc) or path.stem.replace("_", " ").replace("-", " ").title()
            year = next((m.group(0) for k in ("creationDate", "modDate") if (m := _YEAR_RE.search(meta.get(k) or ""))), "")
            native = sum(len(page.get_text().strip()) for page in doc) >= 100 * max(doc.page_count, 1)
        raw = pymupdf4llm.to_markdown(
            str(path), table_strategy="lines_strict",   # strict tables: two-column prose is not a table
            write_images=False, ignore_images=True, ignore_graphics=True,
            page_separators=False, fontsize_limit=3, show_progress=False) if native else ocr_pdf(path)
    except Exception as exc:
        log.error("Extraction failed on %s: %s", path.name, exc)
        return None
    text = postprocess(raw or "")
    if not text:
        log.warning("No text after cleanup: %s", path.name)
        return None
    year = year or extract_year_from_text(text)
    header = [f"# {title}"] + ([f"\n**Publication Year:** {year}"] if year else []) + [f"\n**Source File:** `{path.name}`", "\n---\n"]
    return "\n".join(header) + "\n" + text


def convert_folder(papers, out, skip_existing=True):
    """Convert every PDF under `papers` into OUT/N.md. Returns (success, skipped, failed)."""
    papers, out = Path(papers), Path(out)
    if not papers.is_dir():
        raise ValueError(f"Input folder does not exist: {papers}")
    out.mkdir(parents=True, exist_ok=True)
    index_file = out / "_index.json"
    index = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {}
    pdfs = sorted(papers.rglob("*.pdf"), key=lambda p: (p.parent.name, p.name))
    log.info("Found %d PDF(s) under %s", len(pdfs), papers)
    done = skipped = failed = 0
    for pdf in pdfs:
        key = str(pdf.relative_to(papers))
        if key not in index:
            index[key] = max(index.values(), default=0) + 1
            write_text(index_file, json.dumps(index, indent=2, ensure_ascii=False))
        target = out / f"{index[key]}.md"
        if skip_existing and target.exists() and target.stat().st_size > 0:
            skipped += 1
            continue
        md = pdf_to_markdown(pdf)
        if md is None:
            failed += 1
            continue
        write_text(target, md)
        log.info("[OK] %s -> %s", key, target.name)
        done += 1
    log.info("Done. Success=%d Skipped=%d Failed=%d", done, skipped, failed)
    return done, skipped, failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-skip", action="store_true", help="re-process PDFs that already have output")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    convert_folder(a.papers, a.out, not a.no_skip)   # unusable PDFs are logged, not fatal
    return 0


if __name__ == "__main__":
    sys.exit(main())
