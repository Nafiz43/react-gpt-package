"""Find duplicate articles in a corpus.

Two articles are duplicates when any of these holds:
    doi      the same DOI (from the first two pages of the PDF), confirmed by the text or title
    title    the same normalized title of 5+ real words, unless both have DOIs and they differ,
             confirmed by the text
    text     near-identical text: Jaccard >= 0.85 on 8-word shingles of the first 3,000 words
             (MinHash + LSH finds the candidate pairs; the exact Jaccard decides)
"Confirmed" means the texts overlap (Jaccard >= 0.1 on shingles) or, for a DOI match, the titles are
nearly the same (word Jaccard >= 0.7). A shared DOI or a shared title alone is not enough: first
pages can show another article's DOI, and PDF metadata titles can be typesetting codes shared by
unrelated papers. Junk titles (codes, too few real words) are ignored.
Identical files are caught earlier, by their SHA-256, before conversion.
In each duplicate group the article with the lowest order (the one indexed first) is kept.
"""
import re
import unicodedata
import zlib

DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"<>,;\]\)]+", re.I)
SHINGLE, WORDS, JACCARD = 8, 3000, 0.85
CONFIRM_TEXT, CONFIRM_TITLE = 0.1, 0.7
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
    """Normalized title, or '' when it is too short or looks like a code (e.g. 'OS:TX_1~ABS:AT')."""
    t = unicodedata.normalize("NFKD", title or "").encode("ascii", "ignore").decode()
    if re.search(r"[~|_]|\.\.\d", t):
        return ""
    words = re.findall(r"[a-z0-9]+", t.lower())
    real = [w for w in words if re.fullmatch(r"[a-z]{3,}", w)]
    return " ".join(words) if len(words) >= 5 and len(real) >= 4 else ""


def _word_jaccard(a, b):
    a, b = set(re.findall(r"[a-z]{3,}", a.lower())), set(re.findall(r"[a-z]{3,}", b.lower()))
    return len(a & b) / len(a | b) if a and b else 0.0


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
    sets = [shingles(d.get("text")) for d in docs]
    pos = {d["id"]: i for i, d in enumerate(docs)}
    byid = {d["id"]: d for d in docs}

    def text_sim(x, y):
        a, b = sets[pos[x]], sets[pos[y]]
        return len(a & b) / len(a | b) if a and b else 0.0

    for key, reason in (("doi", "same DOI"), ("title", "same title")):
        groups = {}
        for d in sorted(docs, key=lambda d: d["order"]):
            k = doi[d["id"]] if key == "doi" else norm_title(d.get("title"))
            if k:
                groups.setdefault(k, []).append(d["id"])
        for ids in groups.values():
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    i, j = ids[x], ids[y]
                    if key == "title" and doi[i] and doi[j] and doi[i] != doi[j]:
                        continue
                    sim = text_sim(i, j)
                    tsim = _word_jaccard(byid[i].get("title", ""), byid[j].get("title", ""))
                    if sim >= CONFIRM_TEXT or (key == "doi" and tsim >= CONFIRM_TITLE):
                        union(i, j, reason, round(max(sim, tsim if key == "doi" else 0), 3))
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
