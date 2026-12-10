import hashlib
import io
import logging
import re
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


def _compact_markdown(markdown: str) -> str:
    """Collapse Marker's wide table padding so full tables fit cleanly in one chunk."""
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in markdown.splitlines()]
    return "\n".join(lines)


def chunk_markdown(markdown: str, max_chars: int = 4000) -> list[str]:
    """Split Markdown on ## / ### headers, packing sections up to max_chars."""
    markdown = _compact_markdown(markdown)
    sections = re.split(r"(?m)(?=^#{2,3}\s)", markdown.strip())
    chunks: list[str] = []
    current = ""

    for section in sections:
        section = section.strip()
        if not section:
            continue
        if current and len(current) + len(section) + 2 > max_chars:
            chunks.append(current)
            current = section
        else:
            current = f"{current}\n\n{section}".strip() if current else section

    if current:
        chunks.append(current)
    return chunks


def select_chunk_indices(chunks: list[str], query: str | None, max_chunks: int) -> list[int]:
    """Return sorted indices of top chunks matching query keywords, or first max_chunks if no query."""
    if not chunks:
        return []
    if not query:
        return list(range(min(len(chunks), max_chunks)))

    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    if not terms:
        return list(range(min(len(chunks), max_chunks)))

    scored = sorted(
        enumerate(chunks),
        key=lambda item: sum(item[1].lower().count(t) for t in terms),
        reverse=True,
    )
    return sorted(idx for idx, _ in scored[:max_chunks])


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