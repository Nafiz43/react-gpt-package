"""Batch PDF -> cleaned, numbered Markdown (1.md, 2.md, ...), resumable.

    python -m react_gpt.preprocess PAPERS_DIR OUT_DIR [--workers 8] [--no-skip] [--no-dedup] [--dedup-only]

Finds PDFs in all sub-folders. `_index.json` in OUT_DIR maps each PDF (relative path)
to its number, so numbers stay stable across runs. Duplicates are removed: identical files
before conversion, and articles with the same DOI, the same title or near-identical text
after it (react_gpt.dedup); they go to OUT_DIR/_duplicates/ with a log in _duplicates.csv. Each file starts with a header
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


def pdf_to_markdown(path, layout=False):
    """Cleaned Markdown with a title/year/source header, or None if the PDF is unusable.
    layout=True uses pymupdf4llm's neural layout model (if installed): about 2x slower per page,
    nearly the same text. Off by default."""
    try:
        import pymupdf
        import pymupdf4llm
    except ImportError as exc:
        raise RuntimeError('PDF input requires: pip install "react-gpt[pdf]"') from exc
    if hasattr(pymupdf4llm, "use_layout"):
        pymupdf4llm.use_layout(layout)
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


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _log_duplicates(out, rows):
    """Append rows (file, number, duplicate_of, reason, score) to OUT/_duplicates.csv."""
    import csv
    f = out / "_duplicates.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if new:
            w.writerow(["file", "number", "duplicate_of", "reason", "score"])
        w.writerows(rows)


def _forget(out, changed, index):
    """Remove the output of PDFs whose content changed, and bring back articles archived as copies of them."""
    import csv
    dup_dir, log_file, doi_file = out / "_duplicates", out / "_duplicates.csv", out / "_doi.json"
    for key in changed & set(index):
        for stale in (out / f"{index[key]}.md", dup_dir / f"{index[key]}.md"):
            stale.unlink(missing_ok=True)
    if doi_file.exists():
        dois = json.loads(doi_file.read_text(encoding="utf-8"))
        write_text(doi_file, json.dumps({k: v for k, v in dois.items() if k not in changed}, indent=2, ensure_ascii=False))
    if not log_file.exists():
        return
    with open(log_file, encoding="utf-8", newline="") as h:
        rows = list(csv.DictReader(h))
    keep = []
    for r in rows:
        original = r["duplicate_of"].split(".md (", 1)[-1].removesuffix(")") if r["number"] else r["duplicate_of"]
        if r["file"] in changed:
            continue
        if original in changed:
            archived = dup_dir / f"{r['number']}.md"
            if r["number"] and archived.exists():
                archived.rename(out / archived.name)
            continue
        keep.append(list(r.values()))
    log_file.unlink()
    if keep:
        _log_duplicates(out, keep)


def convert_folder(papers, out, skip_existing=True, workers=1, dedup=True, timeout=600):
    """Convert every PDF under `papers` into OUT/N.md, then remove duplicate articles.
    Returns (success, skipped, failed).

    Identical PDF files (same SHA-256 as one already indexed) are never converted. After
    conversion, dedupe_folder() moves duplicate articles to OUT/_duplicates/ (same DOI, same
    title, or near-identical text); OUT/_duplicates.csv says which article each one duplicates.
    A duplicate is never converted again, so reruns are stable."""
    papers, out = Path(papers), Path(out)
    if not papers.is_dir():
        raise ValueError(f"Input folder does not exist: {papers}")
    out.mkdir(parents=True, exist_ok=True)
    index_file, hash_file = out / "_index.json", out / "_hashes.json"
    index = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {}
    hashes = json.loads(hash_file.read_text(encoding="utf-8")) if hash_file.exists() else {}
    pdfs = sorted(papers.rglob("*.pdf"), key=lambda p: (p.parent.name, p.name))
    log.info("Found %d PDF(s) under %s", len(pdfs), papers)
    keys = [str(p.relative_to(papers)) for p in pdfs]
    current = {key: _sha256(papers / key) for key in keys}   # 1a. hash every file, so a replaced PDF is noticed
    changed = {key for key in keys if hashes.get(key, current[key]) != current[key]}
    if changed:
        log.info("%d PDF(s) changed since the last run; converting again", len(changed))
        _forget(out, changed, index)
    hashes.update(current)
    by_hash = {}
    for key in sorted((k for k in keys if k in index), key=index.get):   # already-indexed files first
        by_hash.setdefault(hashes[key], key)
    same_file = []
    for key in keys:                                   # 1b. index new files, skipping identical copies
        if key in index or any(r[0] == key for r in same_file):
            continue
        h = hashes[key]
        if h in by_hash:
            same_file.append([key, "", by_hash[h], "identical file", 1.0])
            continue
        by_hash[h] = key
        index[key] = max(index.values(), default=0) + 1
    write_text(index_file, json.dumps(index, indent=2, ensure_ascii=False))
    write_text(hash_file, json.dumps(hashes, indent=2, ensure_ascii=False))
    logged = set()
    if (out / "_duplicates.csv").exists():
        import csv
        with open(out / "_duplicates.csv", encoding="utf-8") as h:
            logged = {r["file"] for r in csv.DictReader(h)}
    same_file = [r for r in same_file if r[0] not in logged]
    if same_file:
        _log_duplicates(out, same_file)
        log.info("Skipped %d identical file(s)", len(same_file))

    dup_dir = out / "_duplicates"
    todo, skipped = [], 0
    for key, n in sorted(index.items(), key=lambda kv: kv[1]):
        target = out / f"{n}.md"
        if (dup_dir / f"{n}.md").exists() or (skip_existing and target.exists() and target.stat().st_size > 0):
            skipped += 1
        elif (papers / key).exists():
            todo.append((key, n))
    done = failed = 0
    log.info("Converting %d PDF(s) with %d worker(s)", len(todo), workers)
    if workers > 1:                                    # 2. convert, each PDF in its own process
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(_convert_isolated, papers / k, out / f"{n}.md", timeout): (k, n) for k, n in todo}
            for f in as_completed(futs):
                ok, err = f.result()
                done, failed = done + ok, failed + (not ok)
                if err:
                    log.warning("[FAIL] %s: %s", futs[f][0], err)
                if ok and done % 100 == 0:
                    log.info("[OK] %d of %d converted", done, len(todo))
    else:
        for key, n in todo:
            done, failed = _save(out, key, n, pdf_to_markdown(papers / key), done, failed)
    log.info("Converted. Success=%d Skipped=%d Failed=%d", done, skipped, failed)
    if dedup:                                          # 3. remove duplicate articles
        dedupe_folder(out, papers)
    return done, skipped, failed


def _convert_isolated(pdf, target, timeout):
    """Convert one PDF in a child process (own process group, one thread), so a crash or hang
    affects only this file; on timeout the whole group is killed. Returns (ok, error or '')."""
    import os
    import signal
    import subprocess
    code = ("import sys; from react_gpt.preprocess import pdf_to_markdown; from react_gpt.storage import write_text; "
            "md = pdf_to_markdown(sys.argv[1]); md and write_text(sys.argv[2], md); sys.exit(0 if md else 3)")
    env = {**os.environ, **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")}}
    p = subprocess.Popen([sys.executable, "-c", code, str(pdf), str(target)], env=env, start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        rc = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        return False, f"timed out after {timeout} s"
    if rc == 0:
        return True, ""
    return False, "no usable text" if rc == 3 else f"crashed (exit {rc})"


def _save(out, key, n, md, done, failed):
    if md is None:
        return done, failed + 1
    write_text(out / f"{n}.md", md)
    if (done + 1) % 100 == 0:
        log.info("[OK] %d converted (last: %s -> %d.md)", done + 1, key, n)
    return done + 1, failed


def dedupe_folder(out, papers):
    """Move duplicate articles in OUT (N.md) to OUT/_duplicates/ and log them. Returns the count."""
    from .dedup import find_duplicates, pdf_doi
    out, papers = Path(out), Path(papers)
    index = json.loads((out / "_index.json").read_text(encoding="utf-8"))
    num_to_key = {n: k for k, n in index.items()}
    doi_file = out / "_doi.json"
    dois = json.loads(doi_file.read_text(encoding="utf-8")) if doi_file.exists() else {}
    docs = []
    for md in out.glob("*.md"):
        if not md.stem.isdigit():
            continue
        n = int(md.stem)
        key = num_to_key.get(n, "")
        if key and key not in dois:
            dois[key] = pdf_doi(papers / key) if (papers / key).exists() else ""
        text = md.read_text(encoding="utf-8", errors="ignore")
        title = text.split("\n", 1)[0].lstrip("# ").strip()
        body = text.split("\n---\n", 1)[-1]
        docs.append({"id": n, "order": n, "doi": dois.get(key, ""), "title": title, "text": body})
    write_text(doi_file, json.dumps(dois, indent=2, ensure_ascii=False))
    dups = find_duplicates(docs)
    if dups:
        dup_dir = out / "_duplicates"
        dup_dir.mkdir(exist_ok=True)
        for n, keep, _, _ in dups:
            (out / f"{n}.md").rename(dup_dir / f"{n}.md")
        _log_duplicates(out, [[num_to_key.get(n, ""), n, f"{keep}.md ({num_to_key.get(keep, '')})", r, s]
                              for n, keep, r, s in dups])
    reasons = {}
    for _, _, r, _ in dups:
        reasons[r] = reasons.get(r, 0) + 1
    log.info("Dedup: %d of %d articles were duplicates %s; see %s", len(dups), len(docs), reasons, out / "_duplicates.csv")
    return len(dups)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-skip", action="store_true", help="re-process PDFs that already have output")
    ap.add_argument("--workers", type=int, default=1, help="parallel conversion processes")
    ap.add_argument("--timeout", type=int, default=600, help="seconds allowed per PDF (with --workers > 1)")
    ap.add_argument("--no-dedup", action="store_true", help="skip the duplicate check")
    ap.add_argument("--dedup-only", action="store_true", help="only run the duplicate check on existing output")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.debug else logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")
    if a.dedup_only:
        dedupe_folder(a.out, a.papers)
    else:
        convert_folder(a.papers, a.out, not a.no_skip, a.workers, not a.no_dedup, a.timeout)   # unusable PDFs are logged, not fatal
    return 0


if __name__ == "__main__":
    sys.exit(main())
