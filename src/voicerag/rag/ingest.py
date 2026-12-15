"""Explicit source registry and page-preserving PDF/UTF-8 text ingestion (M2)."""
from __future__ import annotations

from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path
import re
import unicodedata

REGISTRY_FIELDS = ("source_id", "relative_path", "title", "document_version", "permission", "status")


def digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def read_registry(path: str | Path, source_dir: str | Path) -> list[dict]:
    """Read approved, explicitly selected sources; never discover private files."""
    root = Path(source_dir).resolve(strict=True)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(REGISTRY_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Registry requires {', '.join(REGISTRY_FIELDS)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Source registry is empty")
    seen = set()
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in REGISTRY_FIELDS):
            raise ValueError("Source registry has an empty required field")
        row.update({k: row[k].strip() for k in REGISTRY_FIELDS})
        sid = row["source_id"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", sid) or sid in seen:
            raise ValueError("Invalid or duplicate source_id")
        seen.add(sid)
        if row["status"] != "approved":
            raise ValueError(f"Source {sid} is not approved for this build")
        relative = Path(row["relative_path"])
        target = (root / relative).resolve(strict=True)
        if relative.is_absolute() or not target.is_relative_to(root) or not target.is_file():
            raise ValueError(f"Source {sid} must be a file within source_dir")
        if target.suffix.lower() not in {".pdf", ".txt"}:
            raise ValueError("Only PDF and UTF-8 .txt sources are supported")
        row["path"] = target
    return sorted(rows, key=lambda row: row["source_id"])


def normalize_page(text: str) -> str:
    """NFC and horizontal whitespace only; preserve paragraphs, math and terms."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _flags(raw: str, pdf: bool) -> list[str]:
    flags = ["pdf_layout_unverified"] if pdf else []
    if not raw.strip():
        flags.append("no_extractable_text")
    elif len(raw.strip()) < 30:
        flags.append("sparse_text")
    if "\ufffd" in raw or "\x00" in raw:
        flags.append("suspect_unicode")
    if any(unicodedata.category(char) == "Co" for char in raw):
        flags.append("private_use_glyphs_require_review")
    if "\t" in raw or re.search(r"\S[ ]{3,}\S", raw) or raw.count("|") >= 3:
        flags.append("possible_table_or_columns")
    if re.search(r"[=∑∫√≤≥]", raw):
        flags.append("formula_requires_review")
    return flags


def strip_repeated_margins(pages: list[dict]) -> None:
    """Opt-in exact positional margin removal; never assume PDF stream order."""
    if len(pages) < 3:
        return
    limit = max(3, ceil(0.7 * len(pages)))
    for edge in ("header", "footer"):
        counts = Counter()
        for page in pages:
            for line in set(page["margin_candidates"][edge]):
                if (len(line) <= 100 and any(c.isalpha() for c in line)
                        and not re.search(r"[=+*/<>∑∫√≤≥]", line)):
                    counts[line] += 1
        repeated = {line for line, n in counts.items() if n >= limit}
        for page in pages:
            lines = page["text"].splitlines()
            for line in page["margin_candidates"][edge]:
                # If the same text also occurs in the body, keep it for manual review.
                if len(lines) > 1 and line in repeated and lines.count(line) == 1:
                    lines.remove(line)
                    page["removed_margins"].append({"edge": edge, "text": line})
            page["text"] = "\n".join(lines).strip()


def _extract_pdf_page(page):
    margins = {"header": [], "footer": [], "geometry_unverified": False}
    bottom, top = float(page.mediabox.bottom), float(page.mediabox.top)
    band = (top - bottom) * 0.05

    def visitor(text, cm, tm, font, size):
        line = normalize_page(text)
        if not line:
            return
        if ("\n" in line or page.get("/Rotate", 0) % 360
                or list(cm[:4]) != [1, 0, 0, 1] or list(tm[:4]) != [1, 0, 0, 1]
                or tuple(page.cropbox) != tuple(page.mediabox)):
            margins["geometry_unverified"] = True
            return  # Keep uncertain transformed/cropped text for manual review.
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        if top - band <= y <= top:
            margins["header"].append(line)
        if bottom <= y <= bottom + band:
            margins["footer"].append(line)

    return page.extract_text(visitor_text=visitor) or "", margins


def ingest_source(source: dict, *, corpus_id: str, strip_margins: bool = False) -> tuple[dict, list[dict]]:
    path = Path(source["path"])
    payload = path.read_bytes()
    source_hash = digest(payload)  # Raw source bytes: TV4's PDF hash contract.
    if source.get("source_hash") and source["source_hash"].strip().lower() != source_hash:
        raise ValueError(f"Source hash mismatch: {source['source_id']}")
    identity = digest((source["document_version"] + "\0" + source_hash).encode("utf-8"))[:16]
    doc_id = f"doc_{source['source_id']}_{identity}"
    is_pdf = path.suffix.lower() == ".pdf"
    if is_pdf:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(payload))
        if reader.is_encrypted:
            raise ValueError(f"Encrypted PDF requires an unlocked authorized copy: {source['source_id']}")
        extracted = [_extract_pdf_page(page) for page in reader.pages]
    else:
        extracted = []
        for raw in payload.decode("utf-8-sig").split("\f"):
            lines = normalize_page(raw).splitlines()
            extracted.append((raw, {"header": lines[:1], "footer": lines[-1:]}))
    raw_pages = [raw for raw, _ in extracted]
    if not raw_pages:
        raise ValueError("Source has no pages")
    pages = [{"doc_id": doc_id, "page": i, "source_hash": source_hash,
              "raw_text": raw, "text": normalize_page(raw), "flags": _flags(raw, is_pdf),
              "removed_margins": [], "margin_candidates": margins}
             for i, (raw, margins) in enumerate(extracted, 1)]
    if strip_margins:
        strip_repeated_margins(pages)
    # Headers may make an image-only slide look text-rich. Flag weak body text
    # without deleting content or claiming that OCR has recovered the diagram.
    line_counts = Counter(line for p in pages for line in set(p["text"].splitlines()) if line)
    recurrent = {line for line, n in line_counts.items() if len(pages) >= 3 and n >= ceil(0.65 * len(pages))}
    for page in pages:
        if page["margin_candidates"].get("geometry_unverified"):
            page["flags"].append("margin_geometry_unverified")
        page["text_hash"] = digest(page["text"].encode("utf-8"))
        body_lines = [line for line in page["text"].splitlines()
                      if line not in recurrent and not re.fullmatch(r"[\d\s:/.-]+", line)]
        page["body_alpha_chars"] = sum(char.isalpha() for char in "\n".join(body_lines))
        if page["text"] and page["body_alpha_chars"] < 25:
            page["flags"].append("low_body_text_candidate")
        lines = page["text"].splitlines()
        margin_lines = set(page["margin_candidates"]["header"] + page["margin_candidates"]["footer"])
        page["heading"] = next((line for line in lines
                                if line not in margin_lines and line not in recurrent
                                and 4 <= len(line) <= 120
                                and not re.match(r"^[-•◼❑…]", line)
                                and not re.fullmatch(r"[\d\s:/.-]+", line)
                                and not re.search(r"[=∑∫√≤≥]|[.!?]$", line)), "")
        page["heading_status"] = "heuristic_unverified"
        page["status"] = ("needs_ocr_or_review" if not page["text"] else
                          "needs_visual_or_ocr_review" if page["body_alpha_chars"] < 25 else "extracted_needs_review")
    document = {"doc_id": doc_id, "source_id": source["source_id"], "title": source["title"],
                "filename": path.name, "source_relative_path": source["relative_path"],
                "document_version": source["document_version"], "source_hash": source_hash,
                "corpus_id": corpus_id, "source_type": "pdf" if is_pdf else "text",
                "page_numbering": "physical_pdf_1based" if is_pdf else "formfeed_text_1based",
                "page_count": len(pages), "permission": source["permission"],
                "text_hash": digest("\f".join(p["text"] for p in pages).encode("utf-8"))}
    if is_pdf:
        document["pdf_pages"] = len(pages)
    return document, pages
