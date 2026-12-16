import hashlib
import io
import logging
import math
import re
from collections import Counter
from pathlib import Path

import httpx
from pypdf import PdfReader

from app.config import Settings

logger = logging.getLogger("clinical_extract_api")

OCR_CACHE_DIR = Path("/tmp/ocr_cache")


def extract_pdf_text_pypdf(pdf_bytes: bytes, filename: str = "document.pdf") -> str:
    """Built-in pure-Python PDF text extractor fallback when Marker OCR server is not running."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = [f"# {Path(filename).stem}"]
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception:  # noqa: BLE001
            text = page.extract_text() or ""
        cleaned = text.strip()
        if cleaned:
            pages.append(f"## Page {idx}\n\n{cleaned}")
    markdown = "\n\n".join(pages).strip()
    if len(markdown) < 40:
        raise RuntimeError(
            "PDF contains no selectable text (appears to be a scanned image) and Marker OCR is not running. "
            "Start Marker OCR on OCR_BASE_URL to parse scanned PDFs."
        )
    return markdown


async def parse_pdf_to_markdown(pdf_bytes: bytes, filename: str, settings: Settings) -> tuple[str, str]:
    """Send PDF bytes to Marker OCR if reachable, otherwise fall back to built-in pypdf. Returns (markdown, engine)."""
    if settings.ocr_base_url and settings.ocr_base_url.strip():
        url = f"{settings.ocr_base_url.rstrip('/')}/marker/upload"
        files = {"file": (filename, pdf_bytes, "application/pdf")}
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=3.0)) as client:
                resp = await client.post(url, files=files)
                resp.raise_for_status()
                data = resp.json()
            md = data.get("output") or data.get("markdown") or ""
            if md.strip():
                return md, "marker"
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPError) as exc:
            logger.info(
                "Marker OCR unavailable at %s (%s) — falling back to built-in pypdf parser for %s.",
                url,
                type(exc).__name__,
                filename,
            )

    return extract_pdf_text_pypdf(pdf_bytes, filename), "pypdf"


async def parse_pdf_cached(pdf_bytes: bytes, filename: str, settings: Settings) -> str:
    """Cache PDF-to-Markdown output by SHA-256 hash (preferring Marker cache when available)."""
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    marker_cache = OCR_CACHE_DIR / f"{digest}.md"
    pypdf_cache = OCR_CACHE_DIR / f"{digest}_pypdf.md"

    if marker_cache.exists():
        return marker_cache.read_text(encoding="utf-8")

    markdown, engine = await parse_pdf_to_markdown(pdf_bytes, filename, settings)
    if engine == "marker":
        marker_cache.write_text(markdown, encoding="utf-8")
    else:
        pypdf_cache.write_text(markdown, encoding="utf-8")
    return markdown


_OCR_EQ_RE = re.compile(r"(\bn\s*)[¼\[](?=\s*\d)", re.IGNORECASE)
_BOILERPLATE_HEADING_RE = re.compile(
    r"^#{1,3}\s*(?:disclosure|disclosures|acknowledgements?|acknowledgments?|references|"
    r"funding|data\s+sharing|conflict\s+of\s+interest|appendix\s*:\s*collaborators)\b",
    re.IGNORECASE,
)


def _compact_markdown(markdown: str) -> str:
    """Collapse Marker's wide table padding and normalize common OCR math/equals artifacts."""
    lines: list[str] = []
    for line in markdown.splitlines():
        compact = re.sub(r"[ \t]{2,}", " ", line).strip()
        compact = _OCR_EQ_RE.sub(r"\1=", compact)
        lines.append(compact)
    return "\n".join(lines)


def chunk_markdown(markdown: str, max_chars: int = 4000) -> list[str]:
    """Split Markdown on ## / ### headers, packing sections up to max_chars without orphan tiny headers."""
    markdown = _compact_markdown(markdown)
    sections = re.split(r"(?m)(?=^#{2,3}\s)", markdown.strip())
    chunks: list[str] = []
    current = ""

    for section in sections:
        section = section.strip()
        if not section:
            continue
        # Never flush a tiny orphan heading (e.g. "## ORIGINAL ARTICLE") as a standalone chunk
        if current and len(current) >= 250 and len(current) + len(section) + 2 > max_chars:
            chunks.append(current)
            current = section
        else:
            current = f"{current}\n\n{section}".strip() if current else section

    if current:
        chunks.append(current)
    return chunks


def _tokenize_words(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


def select_chunk_indices(chunks: list[str], query: str | None, max_chunks: int) -> list[int]:
    """Return sorted indices of top chunks using length-normalized BM25 + table/boilerplate signals."""
    if not chunks:
        return []
    if not query:
        return list(range(min(len(chunks), max_chunks)))

    q_terms = list(dict.fromkeys(t for t in _tokenize_words(query) if len(t) > 2))
    if not q_terms:
        return list(range(min(len(chunks), max_chunks)))

    doc_tokens = [Counter(_tokenize_words(ch)) for ch in chunks]
    doc_lens = [max(1, sum(c.values())) for c in doc_tokens]
    avg_len = sum(doc_lens) / max(1, len(doc_lens))
    n_docs = len(chunks)
    df = {t: sum(1 for c in doc_tokens if c.get(t, 0) > 0) for t in q_terms}

    q_low = query.lower()
    is_baseline_q = any(k in q_low for k in ("baseline", "characteristics", "demographics", "ecog", "table 1"))
    is_endpoint_q = any(k in q_low for k in ("progression-free", "pfs", "overall survival", "hazard ratio", "efficacy"))
    is_ae_q = any(k in q_low for k in ("adverse", "safety", "toxicity", "discontinuation"))
    wants_boilerplate = any(k in q_low for k in ("disclosure", "funding", "sponsor", "reference", "appendix"))

    scored: list[tuple[float, int]] = []
    for idx, (chunk, tok_counts, dlen) in enumerate(zip(chunks, doc_tokens, doc_lens, strict=True)):
        score = 0.0
        for t in q_terms:
            tf = tok_counts.get(t, 0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
            denom = tf + 1.5 * (0.25 + 0.75 * (dlen / avg_len))
            score += idf * ((tf * 2.5) / denom)

        low = chunk.lower()
        has_table = "|" in chunk and "---" in chunk
        if is_baseline_q:
            if has_table and ("table 1" in low or "baseline characteristics" in low or "demographics" in low):
                score += 8.0
            elif has_table and sum(1 for cue in ("age", "sex", "female", "ecog", "race", "median") if cue in tok_counts) >= 3:
                score += 4.0
        if (
            is_endpoint_q
            and has_table
            and sum(1 for cue in ("pfs", "survival", "hazard", "median", "efficacy", "subgroup") if cue in tok_counts) >= 3
        ):
            score += 4.0
        if (
            is_ae_q
            and (has_table or "safety" in low[:200])
            and sum(
                1 for cue in ("adverse", "grade", "neutropenia", "diarrhoea", "diarrhea", "discontinuation", "safety") if cue in tok_counts
            )
            >= 3
        ):
            score += 4.0

        if not wants_boilerplate and _BOILERPLATE_HEADING_RE.match(chunk.lstrip()):
            score *= 0.15

        scored.append((score, idx))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return sorted(idx for _, idx in scored[:max_chunks])


def select_chunks(chunks: list[str], query: str | None, max_chunks: int) -> list[str]:
    """Return top chunks matching query keywords, or the first max_chunks if no query."""
    return [chunks[i] for i in select_chunk_indices(chunks, query, max_chunks)]


def build_chunk_outline(chunks: list[str], exclude_indices: set[int] | None = None) -> str:
    """Build a compact outline of unread chunks (headings, table cues, and short previews)."""
    excluded = exclude_indices or set()
    lines: list[str] = []
    for idx, chunk in enumerate(chunks):
        if idx in excluded:
            continue
        chunk_lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        headings = [
            ln for ln in chunk_lines if ln.startswith("#") or re.match(r"^table\s+\d+", ln, re.IGNORECASE)
        ]
        has_table = "|" in chunk and "---" in chunk
        preview = " ".join(chunk_lines[:3])[:220]
        heading_str = " ; ".join(headings[:3]) if headings else "(no heading)"
        table_tag = " [TABLE]" if has_table else ""
        lines.append(f"[{idx}]{table_tag} ({len(chunk)} chars) Headings: {heading_str} | Preview: {preview}")
    return "\n".join(lines)


def search_chunks_by_terms(
    chunks: list[str],
    terms: list[str],
    exclude_indices: set[int] | None = None,
    max_hits: int = 3,
) -> list[int]:
    """Find unread chunk indices matching any of the given exact substrings/terms."""
    excluded = exclude_indices or set()
    clean_terms = [t.strip().lower() for t in terms if t and len(t.strip()) >= 2]
    if not clean_terms:
        return []

    scored: list[tuple[int, int]] = []
    for idx, chunk in enumerate(chunks):
        if idx in excluded:
            continue
        low = chunk.lower()
        hits = sum(low.count(t) for t in clean_terms)
        if hits > 0:
            scored.append((hits, idx))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return sorted(idx for _, idx in scored[:max_hits])