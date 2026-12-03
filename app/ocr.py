import hashlib,httpx,re
from pathlib import Path
from app.config import Settings

OCR_CACHE_DIR = Path("/tmp/ocr_cache")


async def parse_pdf_to_markdown(pdf_bytes: bytes, filename: str, settings: Settings) -> str:
    """Send PDF bytes to the Marker OCR service and return Markdown."""
    url = f"{settings.ocr_base_url.rstrip('/')}/marker/upload"
    files = {"file": (filename, pdf_bytes, "application/pdf")}
    async with httpx.AsyncClient(timeout=300.0) as client:
        resp = await client.post(url, files=files)
        resp.raise_for_status()
        data = resp.json()
    return data.get("output") or data.get("markdown") or ""


async def parse_pdf_cached(pdf_bytes: bytes, filename: str, settings: Settings) -> str:
    """Cache Marker OCR output by PDF SHA-256 hash."""
    OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(pdf_bytes).hexdigest()
    cache_path = OCR_CACHE_DIR / f"{digest}.md"

    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    markdown = await parse_pdf_to_markdown(pdf_bytes, filename, settings)
    cache_path.write_text(markdown, encoding="utf-8")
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


def select_chunks(chunks: list[str], query: str | None, max_chunks: int) -> list[str]:
    """Return top chunks matching query keywords, or the first max_chunks if no query."""
    if not query:
        return chunks[:max_chunks]

    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    if not terms:
        return chunks[:max_chunks]

    scored = sorted(
        enumerate(chunks),
        key=lambda item: sum(item[1].lower().count(t) for t in terms),
        reverse=True,
    )
    top_indices = sorted(idx for idx, _ in scored[:max_chunks])
    return [chunks[i] for i in top_indices]