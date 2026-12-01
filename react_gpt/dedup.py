"""Find duplicate articles in a corpus.

Two articles are duplicates when any of these holds:
    doi      the same DOI (from the first two pages of the PDF)
    title    the same normalized title of 5+ words, unless both have DOIs and they differ
    text     near-identical text: Jaccard >= 0.85 on 8-word shingles of the first 3,000 words
             (MinHash + LSH finds the candidate pairs; the exact Jaccard decides)
Identical files are caught earlier, by their SHA-256, before conversion.
In each duplicate group the article with the lowest order (the one indexed first) is kept.
"""
import re
import unicodedata
import zlib

DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"<>,;\]\)]+", re.I)
SHINGLE, WORDS, JACCARD = 8, 3000, 0.85
PERMS, BANDS = 64, 16                      # 16 bands x 4 rows


def pdf_doi(path):
    """First DOI on the first two pages (or in the metadata), lower-case; '' if none."""
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            meta = " ".join(str(v) for v in (doc.metadata or {}).values() if v)
            text = meta + "\n" + "\n".join(doc[i].get_text() for i in range(min(2, doc.page_count)))
    except Exception:
        return ""
    m = DOI_RE.search(text)
    return m.group(0).rstrip(".").lower() if m else ""


def norm_title(title):
    t = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z0-9]+", t)
    return " ".join(words) if len(words) >= 5 else ""


def shingles(text):
    w = re.findall(r"[a-z0-9]+", (text or "").lower())[:WORDS]
    return {zlib.crc32(" ".join(w[i:i + SHINGLE]).encode()) for i in range(max(len(w) - SHINGLE + 1, 0))}


def _minhash(sets):
    import numpy as np
    rng = np.random.default_rng(12345)
    p = np.uint64((1 << 61) - 1)
    a = rng.integers(1, 1 << 61, PERMS, dtype=np.uint64)
    b = rng.integers(0, 1 << 61, PERMS, dtype=np.uint64)
    sig = []
    for s in sets:
        if not s:
            sig.append(None)
            continue
        x = np.fromiter(s, dtype=np.uint64)
        sig.append(((np.outer(x, a) + b) % p).min(axis=0))   # ponytail: uint64 wrap-around is fine for hashing
    return sig


def find_duplicates(docs):
    """docs: list of dicts with id, order, doi, title, text. Returns [(dup_id, kept_id, reason, score)]."""
    parent = {d["id"]: d["id"] for d in docs}
    order = {d["id"]: d["order"] for d in docs}
    why = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y, reason, score):
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        keep, drop = (rx, ry) if order[rx] <= order[ry] else (ry, rx)
        parent[drop] = keep
        why[drop] = (reason, score)

    doi = {d["id"]: d.get("doi") or "" for d in docs}
    seen = {}
    for d in sorted(docs, key=lambda d: d["order"]):
        if doi[d["id"]]:
            if doi[d["id"]] in seen:
                union(seen[doi[d["id"]]], d["id"], "same DOI", 1.0)
            else:
                seen[doi[d["id"]]] = d["id"]
    seen = {}
    for d in sorted(docs, key=lambda d: d["order"]):
        t = norm_title(d.get("title"))
        if not t:
            continue
        if t in seen and not (doi[seen[t]] and doi[d["id"]] and doi[seen[t]] != doi[d["id"]]):
            union(seen[t], d["id"], "same title", 1.0)
        seen.setdefault(t, d["id"])
    sets = [shingles(d.get("text")) for d in docs]
    sig = _minhash(sets)
    rows = PERMS // BANDS
    buckets = {}
    for i, s in enumerate(sig):
        if s is not None:
            for bnd in range(BANDS):
                buckets.setdefault((bnd, s[bnd * rows:(bnd + 1) * rows].tobytes()), []).append(i)
    checked = set()
    for ids in buckets.values():
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                i, j = ids[x], ids[y]
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                jac = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
                if jac >= JACCARD:
                    union(docs[i]["id"], docs[j]["id"], "near-identical text", round(jac, 3))
    out = []
    for d in docs:
        if find(d["id"]) != d["id"]:
            reason, score = why.get(d["id"], ("same group", 1.0))
            out.append((d["id"], find(d["id"]), reason, score))
    return out
