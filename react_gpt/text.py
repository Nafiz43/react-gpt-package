"""Text utilities for research articles: PDF-to-Markdown cleanup, reference cutting,
word caps, and term mention counts. Pure standard library."""
import re
import unicodedata
from collections import Counter
from typing import Optional

# =========================================================================== #
# Regex constants
# =========================================================================== #

# ---------------------------------------------------------------------------
# Trailing section stripping
# ---------------------------------------------------------------------------
_STRIP_SECTION_RE = re.compile(
    r"^\s*"
    r"(?:(?:[0-9]+|[IVXivx]+)[\.\s]\s*)?"
    r"("
    r"acknowledg(?:e?ment|e?ments)"
    r"|references?(?:\s+cited)?"
    r"|literature\s+cited"
    r"|bibliography"
    r"|works\s+cited"
    r"|citations?"
    r"|reference\s+list"
    r"|funding(?:\s+sources?)?"
    r"|conflict(?:s)?\s+of\s+interest(?:s)?"
    r"|disclosure(?:s)?"
    r"|author\s+contribution(?:s)?"
    r"|competing\s+interest(?:s)?"
    r"|supplementary(?:\s+(?:material|data|information))?"
    r"|supporting\s+information"
    r"|appendix"
    r"|data\s+availability(?:\s+statement)?"
    r"|ethics\s+(?:statement|approval|declaration)"
    r"|declaration(?:s)?\s+of\s+(?:interest|competing)"
    r")"
    r"(?:\s+and\s+\w+(?:\s+\w+)*)?"
    r"\s*:?\s*$",
    flags=re.IGNORECASE,
)

# Catches ## References, **Acknowledgments**, etc.
_INLINE_SECTION_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2})?(?:[0-9]+|[IVXivx]+)?[\.\s]*"
    r"(?P<keyword>"
    r"acknowledg(?:e?ment|e?ments)"
    r"|references?(?:\s+cited)?"
    r"|literature\s+cited"
    r"|bibliography|works\s+cited|citations?|reference\s+list"
    r"|funding(?:\s+sources?)?"
    r"|conflict(?:s)?\s+of\s+interest(?:s)?"
    r"|disclosure(?:s)?"
    r"|author\s+contribution(?:s)?"
    r"|competing\s+interest(?:s)?"
    r"|supplementary(?:\s+(?:material|data|information))?"
    r"|supporting\s+information"
    r"|appendix"
    r"|data\s+availability(?:\s+statement)?"
    r"|ethics\s+(?:statement|approval|declaration)"
    r"|declaration(?:s)?\s+of\s+(?:interest|competing)"
    r")"
    r"(?:\s+and\s+[\w\s]+)?"
    r"(?:\*{1,2})?\s*:?\s*$",
    flags=re.IGNORECASE,
)

# Bare single-word heading leftover after noise stripping
_FUZZY_SECTION_RE = re.compile(
    r"^(references?|bibliography|acknowledgements?|acknowledgments?"
    r"|funding|appendix|disclosures?)$",
    flags=re.IGNORECASE,
)

# Headings of the article body. Text that follows one of these is never "trailing".
_MAIN_SECTION_RE = re.compile(
    r"^[\s#*_]*(?:(?:[0-9]+(?:\.[0-9]+)*|[IVX]+)[.)\s]\s*)?[*_]*"
    r"(?:introduction|background|(?:(?:materials?|patients?|subjects?)\s+and\s+)?methods?(?:\s+and\s+materials?)?|methodology"
    r"|experimental\s+(?:section|procedures?)|results?(?:\s+and\s+discussions?)?|findings"
    r"|discussions?(?:\s+and\s+conclusions?)?|conclusions?)"
    r"[\s*_:.]*$",
    flags=re.IGNORECASE,
)
_RESULT_SECTION_RE = re.compile(r"results?|findings|discussions?|conclusions?", re.IGNORECASE)
_APPENDIX_RE = re.compile(r"[\s#*_]*(?:(?:\d+|[IVX]+)[.)\s]\s*)?[*_]*"
                          r"(?:appendi(?:x|ces)(?:\s+[A-Z0-9]{1,3})?(?:\s*[:.]\s.*)?|supplement(?:ary|al)\s+(?:materials?|data|information)|supporting\s+information)[\s*_:.]*$",
                          re.IGNORECASE)
_REFERENCE_SECTION_RE = re.compile(r"references?\b|literature\s+cited|bibliography|works\s+cited|citations?\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Header / footer noise
# ---------------------------------------------------------------------------
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

_HEADER_FOOTER_RE = re.compile(
    r"^(\s*("
    r"page\s+\d+"
    r"|\d+\s*/\s*\d+"
    r"|©.*"
    r"|received:.*"
    r"|accepted:.*"
    r"|available\s+online.*"
    r"|doi\s*:.*"
    r"|downloaded\s+from.*"
    r"|published\s+by.*"
    r"|all\s+rights\s+reserved.*"
    r"|www\.\S+"
    r")\s*)$",
    flags=re.IGNORECASE,
)

_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")

# Spaced-out running header: "C r i t i c a l  R e v i e w s …"
_SPACED_HEADER_RE = re.compile(
    r"^(?:[A-Za-z0-9]{1,2}\s+){6,}[A-Za-z0-9]{1,2}$"
)

# ---------------------------------------------------------------------------
# Content cleanup
# ---------------------------------------------------------------------------
# Unresolved PDF character ID references (broken font encodings)
_CID_RE = re.compile(r"\(cid:\d+\)")

# Pipe-flood detection: lines where >40% of non-space chars are pipes
_MAX_PIPE_RATIO = 0.40

_LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
    "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
}


# =========================================================================== #
# Postprocessing helpers
# =========================================================================== #

def normalize_text(text: str) -> str:
    """Fix ligatures, normalize unicode, strip null bytes."""
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    return text


def remove_cid_references(text: str) -> str:
    """
    Strip unresolved PDF character ID references like (cid:21).
    Appears when the PDF uses a custom font encoding (common in Bentham
    Science and some Elsevier journals). Applied first so downstream
    steps see clean text.
    """
    text = _CID_RE.sub("", text)
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and re.search(r"[A-Za-z0-9]", stripped):
            lines.append(line)
        elif not stripped:
            lines.append("")
    return "\n".join(lines)


def remove_header_footer_noise(text: str) -> str:
    """
    Strip:
    - Pure page numbers
    - Journal boilerplate (DOI, received/accepted dates, etc.)
    - Spaced-out running headers ("C r i t i c a l  R e v i e w s …")
    - Standalone footnote / URL lines
    """
    cleaned = []
    for line in text.splitlines():
        stripped = line.strip()

        if _PAGE_NUMBER_RE.match(line):
            continue
        if _HEADER_FOOTER_RE.match(line):
            continue
        if len(stripped) > 10 and _SPACED_HEADER_RE.match(stripped):
            continue
        if re.match(r"^\s*(\d+\s+)?https?://\S+\s*$", line):
            continue

        cleaned.append(line)
    return "\n".join(cleaned)


def remove_pipe_flood(text: str) -> str:
    """
    Remove lines that are overwhelmingly pipe characters — spurious Markdown
    table rows generated when paragraph text was mis-detected as a table.
    Lines with >40% pipes are de-piped back into plain prose.
    Pure Markdown separator rows (| --- | --- |) are dropped when orphaned.
    """
    _sep_re = re.compile(r"^\|[\s\-\|]+\|$")
    cleaned = []
    prev_was_table_header = False

    for line in text.splitlines():
        stripped = line.strip()

        if _sep_re.match(stripped):
            if prev_was_table_header:
                cleaned.append(line)
            prev_was_table_header = False
            continue

        if "|" in stripped:
            non_space = stripped.replace(" ", "")
            if non_space:
                pipe_ratio = non_space.count("|") / len(non_space)
                if pipe_ratio > _MAX_PIPE_RATIO:
                    prose = re.sub(r"\|+", " ", stripped).strip()
                    prose = re.sub(r"\s{2,}", " ", prose)
                    if prose and re.search(r"[A-Za-z0-9]", prose):
                        cleaned.append(prose)
                    prev_was_table_header = False
                    continue

        cleaned.append(line)
        prev_was_table_header = bool(
            stripped and stripped.startswith("|") and stripped.endswith("|")
        )

    return "\n".join(cleaned)


def truncate_at_trailing_sections(text: str) -> str:
    """
    Remove trailing sections (references, funding, ethics, ...).
    After the last body heading, cut everything from the first such heading onward. Before it (an ethics
    note inside Methods, references placed ahead of Methods), drop only that section: up to the next
    heading, or for a reference list up to the next body heading.
    Handles plain / ALL-CAPS / numbered / markdown-heading / bold variants,
    plus fuzzy bare-keyword match for headings left alone after noise stripping.
    """
    lines = text.splitlines()
    last_main = max((i for i, line in enumerate(lines) if _MAIN_SECTION_RE.match(line)), default=-1)
    kept, skipping, body = [], None, False   # skipping: None, "section" or "references"

    for i, line in enumerate(lines):
        stripped = line.strip()
        if body and _APPENDIX_RE.match(line):   # an appendix can have its own Methods and Results
            break
        if stripped and (
            _STRIP_SECTION_RE.match(line)
            or _INLINE_SECTION_RE.match(line)
            or _FUZZY_SECTION_RE.match(stripped)
        ):
            if i > last_main:
                break
            skipping = "references" if _REFERENCE_SECTION_RE.search(line) else "section"
        elif _MAIN_SECTION_RE.match(line) or (skipping == "section" and re.match(r"\s*(?:#{1,6}\s|\*\*[^*]+\*\*\s*$)", line)):
            skipping = None
            body = body or bool(_RESULT_SECTION_RE.search(line))
        if not skipping:
            kept.append(line)

    return "\n".join(kept)


def clean_excessive_whitespace(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text)


def postprocess(text: str) -> str:
    """Full postprocessing pipeline applied after pymupdf4llm extraction."""
    text = normalize_text(text)
    text = remove_cid_references(text)
    text = remove_header_footer_noise(text)
    text = remove_pipe_flood(text)
    text = truncate_at_trailing_sections(text)
    text = clean_excessive_whitespace(text)
    return text.strip()


def extract_year_from_text(text: str) -> str:
    """
    Return the most-frequent modern year (>=2000) in the first 50 lines
    instead of the first year seen (which is often a citation year).
    """
    head = "\n".join(text.splitlines()[:50])
    all_years = _YEAR_RE.findall(head)
    if not all_years:
        return ""
    modern = [y for y in all_years if int(y) >= 2000]
    pool   = modern if modern else all_years
    return Counter(pool).most_common(1)[0][0]


_REF_HEADING_RE = re.compile(r"^\s*(references?|reference)\s*:?\s*$", flags=re.IGNORECASE)


def truncate_at_references(text: str) -> str:
    """Cut at the first stand-alone 'References' heading line."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _REF_HEADING_RE.match(line):
            return "\n".join(lines[:i]).rstrip()
    return text


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def cap_words(text: str, cap: int) -> str:
    """Keep the first `cap` whitespace-separated words."""
    tokens = re.findall(r"\S+", text)
    return text if len(tokens) <= cap else " ".join(tokens[:cap])


def count_mentions(terms, texts) -> Counter:
    """Case-sensitive mentions of each term; a match may not touch a letter or digit
    (so "_ABCG2_" and "ABCG2-mediated" count, "ABCG21" does not)."""
    pats = {t: re.compile(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])") for t in dict.fromkeys(terms)}
    counts = Counter()
    for text in texts:
        for term, pat in pats.items():
            if term in text:   # cheap pre-check before the regex
                counts[term] += len(pat.findall(text))
    return counts


# ---------------- co-mention networks ----------------
GENE_SYMBOL_RE = re.compile(r"\b[A-Z][A-Z0-9-]{2,}\b")
# Upper-case tokens that are gene symbols but in papers are mostly acronyms or words.
AMBIGUOUS_SYMBOLS = frozenset({
    "HGS", "CAT", "SET", "MAX", "REST", "CAST", "IMPACT", "SHE", "WAS", "PIGS", "CEL", "GAN",
    "CAN", "ACE", "TAT", "SCD", "ARC", "ATP", "COX", "MRI", "PET", "CT", "AIM", "CAP", "MAL",
    "STAR", "TEC", "SRI", "ROC", "CLOCK", "MARS", "SPR", "PAH", "CRP", "BMI", "HR", "DAP",
    "NHS", "FAS", "PDF", "TIME", "MET1", "IDS", "ICE", "SDS", "VIP", "SI", "GC", "CS", "MS"})
UNIT_SPLIT = {"sentence": r"(?<=[.;!?])\s+|\n+", "paragraph": r"\n\s*\n"}   # kept for old callers; use split_units
_BLOCK_LINE = re.compile(r"\s*(\||#|[-*+] |\d+[.)] |!\[|<br>)")   # table row, heading, list item, image


def join_lines(text):
    """Join the line breaks a PDF layout puts inside a sentence. Blank lines (paragraphs) and
    block lines (table rows, headings, list items) stay; a hyphen at a line end before a
    lower-case letter is removed ("muta-\ntion" -> "mutation")."""
    out = []
    for line in text.split("\n"):
        if out and line.strip() and out[-1].strip() and not _BLOCK_LINE.match(line) and not _BLOCK_LINE.match(out[-1]):
            prev = out[-1].rstrip()
            if re.search(r"[a-z]-$", prev) and line.lstrip()[:1].islower():
                out[-1] = prev[:-1] + line.lstrip()
            else:
                out[-1] = prev + " " + line.lstrip()
        else:
            out.append(line)
    return "\n".join(out)


def split_units(text, unit="sentence"):
    """Text units: "paragraph" = blank-line blocks; "sentence" = sentences after join_lines, so a
    sentence that a PDF line break cuts stays whole. Lines that are not joined (table rows,
    headings, list items) stay separate units."""
    if unit == "paragraph":
        return re.split(UNIT_SPLIT["paragraph"], text)
    return [s for s in re.split(r"(?<=[.;!?])\s+|\n+", join_lines(text)) if s.strip()]


def co_mentions(texts, terms, unit="sentence", context=None, token_re=GENE_SYMBOL_RE):
    """Term pairs named together in one text unit.

    Returns {(a, b): set of text indices} with a < b. `unit` is "sentence" or "paragraph";
    `context` is an optional regex a unit must match to count (e.g. "surviv|prognos").
    Terms are found as tokens of `token_re` (default: gene-symbol-like upper-case tokens)."""
    terms = set(terms)
    ctx = re.compile(context, re.I) if context else None
    pairs = {}
    for i, text in enumerate(texts):
        for part in split_units(text, unit):
            if ctx and not ctx.search(part):
                continue
            hit = sorted(set(token_re.findall(part)) & terms)
            for a in range(len(hit)):
                for b in range(a + 1, len(hit)):
                    pairs.setdefault((hit[a], hit[b]), set()).add(i)
    return pairs
