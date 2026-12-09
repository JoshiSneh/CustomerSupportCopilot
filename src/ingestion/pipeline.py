"""Stage source documents and incrementally build the FAISS knowledge index.

Run from the repository root with:

    python -m src.ingestion.pipeline

Source files are read from data/raw. Staged JSON is written to data/staging,
and the runtime FAISS artifacts are written to vector_store. The existing
data/processed directory is intentionally left untouched.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.core.config import settings

logger = logging.getLogger("support_copilot.ingestion")

PIPELINE_VERSION = 1
MAX_MANUAL_CHUNK_CHARS = 1400
EMBED_BATCH_SIZE = 16
MANUAL_FILENAME = "cisco_asr903_manual.pdf"
TICKETS_FILENAME = "tickets_sample.csv"
MANUAL_STAGE_FILENAME = "manual_staged.json"
TICKETS_STAGE_FILENAME = "tickets_staged.json"
MANIFEST_FILENAME = "pipeline_manifest.json"
INDEX_FILENAME = "store.index"
DOCS_FILENAME = "docs.json"
EMBEDDINGS_FILENAME = "embeddings.npy"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_files(manual_path: Path | None, tickets_path: Path | None) -> dict[str, Path]:
    sources = {
        "manual": manual_path or settings.raw_data_dir / MANUAL_FILENAME,
        "tickets": tickets_path or settings.raw_data_dir / TICKETS_FILENAME,
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required input file(s) not found: " + ", ".join(missing))
    return sources


def _pipeline_config() -> dict[str, Any]:
    return {
        "pipeline_version": PIPELINE_VERSION,
        "embedding_model_id": settings.bedrock_embed_model_id,
        "aws_region": settings.aws_region,
        "manual_chunk_chars": MAX_MANUAL_CHUNK_CHARS,
    }


def _source_fingerprints(sources: dict[str, Path]) -> dict[str, dict[str, str]]:
    return {
        name: {"filename": path.name, "sha256": _sha256_file(path)}
        for name, path in sources.items()
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _load_manifest() -> dict[str, Any] | None:
    path = settings.staging_data_dir / MANIFEST_FILENAME
    try:
        value = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _load_vector_artifacts() -> tuple[list[dict[str, Any]], np.ndarray] | None:
    """Load a row-aligned docs/embeddings snapshot, returning None if invalid."""
    vector_dir = settings.vector_store_dir
    index_path = vector_dir / INDEX_FILENAME
    docs_path = vector_dir / DOCS_FILENAME
    embeddings_path = vector_dir / EMBEDDINGS_FILENAME
    if not all(path.is_file() for path in (index_path, docs_path, embeddings_path)):
        return None

    try:
        index = faiss.read_index(str(index_path))
        docs_by_row = _read_json(docs_path)
        embeddings = np.load(embeddings_path, allow_pickle=False).astype("float32")
        count = int(index.ntotal)
        if not isinstance(docs_by_row, dict) or count == 0:
            return None
        if count != len(docs_by_row) or embeddings.ndim != 2 or embeddings.shape[0] != count:
            return None
        if embeddings.shape[1] != int(index.d):
            return None

        docs = [docs_by_row[str(row)] for row in range(count)]
        if not all(isinstance(item, dict) for item in docs):
            return None
        return docs, embeddings
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        logger.warning("Existing vector artifacts are incomplete or invalid; rebuilding them.")
        return None


def _is_up_to_date(
    manifest: dict[str, Any] | None,
    sources: dict[str, dict[str, str]],
    config: dict[str, Any],
    artifacts_valid: bool,
) -> bool:
    if not manifest:
        return False
    if manifest.get("sources") != sources or manifest.get("config") != config:
        return False
    if not all(
        (settings.staging_data_dir / filename).is_file()
        for filename in (MANUAL_STAGE_FILENAME, TICKETS_STAGE_FILENAME)
    ):
        return False
    return artifacts_valid


def _clean_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if float(value).is_integer():
            return str(int(value))
    return re.sub(r"\s+", " ", str(value)).strip()


def _split_long_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]

    sentences = re.split(r"(?<=[.!?])\s+", block)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            words = sentence.split()
            for word in words:
                if current and len(current) + len(word) + 1 > max_chars:
                    parts.append(current)
                    current = ""
                current = f"{current} {word}".strip()
            continue

        if current and len(current) + len(sentence) + 1 > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()

    if current:
        parts.append(current)
    return parts


def _chunk_markdown(text: str, max_chars: int) -> list[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0

    for block in blocks:
        for part in _split_long_block(block, max_chars):
            additional_length = len(part) + (2 if current else 0)
            if current and current_length + additional_length > max_chars:
                chunks.append("\n\n".join(current))
                current = []
                current_length = 0
                additional_length = len(part)
            current.append(part)
            current_length += additional_length

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def stage_manual(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract the PDF as page-aware Markdown chunks and save them to staging."""
    try:
        import pymupdf
        import pymupdf4llm
    except ImportError as exc:
        raise RuntimeError(
            "PDF staging needs the optional scripts dependencies. "
            'Install them with: pip install -e ".[scripts]"'
        ) from exc

    document = pymupdf.open(str(pdf_path))
    try:
        pages = pymupdf4llm.to_markdown(document, page_chunks=True)
    finally:
        document.close()

    staged: list[dict[str, Any]] = []
    chunk_number = 0
    for page_number, page in enumerate(pages, start=1):
        markdown = str(page.get("text") or "").strip()
        if not markdown:
            continue

        headings = ["", "", ""]
        current_lines: list[str] = []
        sections: list[tuple[str, str]] = []

        def flush_section() -> None:
            body = "\n".join(current_lines).strip()
            current_lines.clear()
            if body:
                heading_path = " > ".join(part for part in headings if part) or "General"
                sections.append((heading_path, body))

        for line in markdown.splitlines():
            match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
            if not match:
                current_lines.append(line)
                continue

            flush_section()
            level = len(match.group(1)) - 1
            headings[level] = match.group(2).strip().strip("*_")
            for child in range(level + 1, len(headings)):
                headings[child] = ""
        flush_section()

        for heading_path, body in sections:
            for chunk in _chunk_markdown(body, MAX_MANUAL_CHUNK_CHARS):
                chunk_number += 1
                section_parts = heading_path.split(" > ")
                staged.append(
                    {
                        "doc_id": f"MANUAL-P{page_number}-C{chunk_number}",
                        "source_type": "manual",
                        "source": pdf_path.name,
                        "page_number": page_number,
                        "section": section_parts[0],
                        "subsection": section_parts[-1] if len(section_parts) > 1 else "",
                        "heading_path": heading_path,
                        "has_table": bool(re.search(r"^\|.+\|$", chunk, flags=re.MULTILINE)),
                        "text": f"Section: {heading_path}\n\n{chunk}",
                    }
                )

    if not staged:
        raise ValueError(f"No readable manual text was extracted from {pdf_path}.")
    _write_json_atomic(settings.staging_data_dir / MANUAL_STAGE_FILENAME, staged)
    logger.info("Staged %d manual chunks.", len(staged))
    return staged


def stage_tickets(csv_path: Path) -> list[dict[str, Any]]:
    """Normalize ticket CSV rows into index-ready records and save to staging."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Ticket staging needs the optional scripts dependencies. "
            'Install them with: pip install -e ".[scripts]"'
        ) from exc

    frame = pd.read_csv(csv_path)
    frame.columns = [str(column).strip() for column in frame.columns]
    required = {"Ticket ID", "Ticket Description"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(
            f"Ticket CSV is missing required column(s): {', '.join(missing)}"
        )

    staged: list[dict[str, Any]] = []
    for row_number, row in frame.iterrows():
        ticket_id = _clean_value(row.get("Ticket ID")) or str(row_number + 1)
        product = _clean_value(row.get("Product Purchased")) or "Unknown product"
        description = _clean_value(row.get("Ticket Description"))
        subject = _clean_value(row.get("Ticket Subject"))
        resolution = _clean_value(row.get("Resolution"))
        description = description.replace("{product_purchased}", product)
        resolution = resolution.replace("{product_purchased}", product)
        ticket_type = _clean_value(row.get("Ticket Type"))
        status = _clean_value(row.get("Ticket Status"))
        priority = _clean_value(row.get("Ticket Priority"))

        text_parts = [
            f"Ticket ID: {ticket_id} | Product: {product}",
            f"Type: {ticket_type or 'Unknown'} | Priority: {priority or 'Unknown'}",
            f"Status: {status or 'Unknown'}",
        ]
        if subject:
            text_parts.append(f"Subject: {subject}")
        text_parts.append(f"Description: {description}")
        text_parts.append(f"Resolution: {resolution or 'No resolution recorded.'}")

        staged.append(
            {
                "doc_id": f"TICKET-{ticket_id}-{row_number + 1}",
                "source_type": "ticket",
                "source": csv_path.name,
                "ticket_id": ticket_id,
                "product": product,
                "ticket_type": ticket_type,
                "status": status,
                "priority": priority,
                "text": "\n".join(text_parts),
            }
        )

    if not staged:
        raise ValueError(f"No ticket rows were read from {csv_path}.")
    _write_json_atomic(settings.staging_data_dir / TICKETS_STAGE_FILENAME, staged)
    logger.info("Staged %d tickets.", len(staged))
    return staged


def _read_staged(path: Path) -> list[dict[str, Any]] | None:
    try:
        value = _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        return None
    return value


def _records_for_source(
    source_type: str,
    docs: list[dict[str, Any]],
    embeddings: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    indices = [index for index, item in enumerate(docs) if item.get("source_type") == source_type]
    if not indices:
        return [], np.empty((0, embeddings.shape[1]), dtype="float32")
    return [docs[index] for index in indices], embeddings[indices].copy()


async def _embed_in_batches(embedder: Any, texts: list[str]) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        vectors.extend(await embedder.aembed_documents(batch))
        logger.info("Embedded %d of %d chunks.", min(start + len(batch), len(texts)), len(texts))

    result = np.asarray(vectors, dtype="float32")
    if result.ndim != 2 or result.shape[0] != len(texts):
        raise ValueError("The embedding service returned an unexpected vector shape.")
    if not np.isfinite(result).all():
        raise ValueError("The embedding service returned non-finite values.")
    if np.any(np.linalg.norm(result, axis=1) == 0):
        raise ValueError("The embedding service returned an empty vector.")
    return result


def _save_vector_artifacts(
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
) -> None:
    settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
    settings.staging_data_dir.mkdir(parents=True, exist_ok=True)

    if not records or embeddings.shape[0] != len(records):
        raise ValueError("Cannot write vector artifacts with mismatched documents and embeddings.")

    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(embeddings)
    docs_by_row = {str(row): record for row, record in enumerate(records)}

    with tempfile.TemporaryDirectory(
        prefix=".vector-build-",
        dir=settings.staging_data_dir,
    ) as temporary_dir:
        temporary = Path(temporary_dir)
        faiss.write_index(index, str(temporary / INDEX_FILENAME))
        np.save(temporary / EMBEDDINGS_FILENAME, embeddings)
        _write_json_atomic(temporary / DOCS_FILENAME, docs_by_row)

        for filename in (INDEX_FILENAME, DOCS_FILENAME, EMBEDDINGS_FILENAME):
            os.replace(temporary / filename, settings.vector_store_dir / filename)


def run_pipeline(
    manual_path: Path | None = None,
    tickets_path: Path | None = None,
    *,
    force: bool = False,
    check_only: bool = False,
) -> bool:
    """Build the index, re-embedding only sources whose content changed.

    Returns True if the index is already current or was successfully built.
    Returns False in check-only mode when a build is needed.
    """
    sources = _source_files(manual_path, tickets_path)
    fingerprints = _source_fingerprints(sources)
    config = _pipeline_config()
    manifest = _load_manifest()
    existing = _load_vector_artifacts()

    if not force and _is_up_to_date(
        manifest,
        fingerprints,
        config,
        artifacts_valid=existing is not None,
    ):
        logger.info("Inputs and index are unchanged; no staging or embedding work is needed.")
        return True

    reusable = bool(
        not force
        and manifest
        and manifest.get("config") == config
        and existing is not None
    )
    if check_only:
        if reusable:
            logger.info("Source changes detected. Only changed source(s) need re-embedding.")
        else:
            logger.info("A full staging and index build is required.")
        return False

    if reusable:
        old_sources = manifest.get("sources", {})
        old_docs, old_embeddings = existing
        manual_records, manual_vectors = _records_for_source("manual", old_docs, old_embeddings)
        ticket_records, ticket_vectors = _records_for_source("ticket", old_docs, old_embeddings)
        manual_changed = old_sources.get("manual") != fingerprints["manual"]
        tickets_changed = old_sources.get("tickets") != fingerprints["tickets"]
    else:
        manual_records, ticket_records = [], []
        manual_vectors = ticket_vectors = np.empty((0, 0), dtype="float32")
        manual_changed = tickets_changed = True

    staged_manual = _read_staged(settings.staging_data_dir / MANUAL_STAGE_FILENAME)
    if manual_changed or not staged_manual:
        staged_manual = stage_manual(sources["manual"])
    elif not manual_records:
        manual_records = staged_manual
        manual_changed = True

    staged_tickets = _read_staged(settings.staging_data_dir / TICKETS_STAGE_FILENAME)
    if tickets_changed or not staged_tickets:
        staged_tickets = stage_tickets(sources["tickets"])
    elif not ticket_records:
        ticket_records = staged_tickets
        tickets_changed = True

    from langchain_aws import BedrockEmbeddings

    embedder = BedrockEmbeddings(
        model_id=settings.bedrock_embed_model_id,
        region_name=settings.aws_region,
    )

    if manual_changed:
        logger.info("Embedding manual chunks.")
        manual_records = staged_manual
        manual_vectors = asyncio.run(
            _embed_in_batches(embedder, [str(item["text"]) for item in manual_records])
        )
    else:
        logger.info("Reusing unchanged manual embeddings.")

    if tickets_changed:
        logger.info("Embedding ticket records.")
        ticket_records = staged_tickets
        ticket_vectors = asyncio.run(
            _embed_in_batches(embedder, [str(item["text"]) for item in ticket_records])
        )
    else:
        logger.info("Reusing unchanged ticket embeddings.")

    records = manual_records + ticket_records
    if manual_vectors.shape[1] != ticket_vectors.shape[1]:
        raise ValueError("Manual and ticket embedding dimensions do not match.")
    vectors = np.concatenate((manual_vectors, ticket_vectors), axis=0)
    _save_vector_artifacts(records, vectors)

    new_manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "sources": fingerprints,
        "document_counts": {
            "manual": len(manual_records),
            "tickets": len(ticket_records),
            "total": len(records),
        },
    }
    _write_json_atomic(settings.staging_data_dir / MANIFEST_FILENAME, new_manifest)
    logger.info(
        "Index build complete: %d manual chunks and %d tickets.",
        len(manual_records),
        len(ticket_records),
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", type=Path, help="Override the default manual PDF path.")
    parser.add_argument("--tickets", type=Path, help="Override the default ticket CSV path.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-extract and re-embed both source files, even when unchanged.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether a rebuild is needed without calling the embedding service.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    up_to_date_or_built = run_pipeline(
        args.manual,
        args.tickets,
        force=args.force,
        check_only=args.check,
    )
    if args.check and not up_to_date_or_built:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
