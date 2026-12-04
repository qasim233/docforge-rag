"""Fingerprint supported top-level source documents for index freshness checks."""

import hashlib
import json
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".html", ".htm", ".pdf"})


def source_documents_fingerprint(data_dir: str | Path) -> str:
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Document source directory does not exist: {directory}")

    documents = []
    paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )
    for path in paths:
        file_digest = hashlib.sha256()
        with path.open("rb") as source_file:
            for block in iter(lambda: source_file.read(1024 * 1024), b""):
                file_digest.update(block)
        documents.append((path.name, file_digest.hexdigest()))

    payload = json.dumps(documents, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_source_fingerprint(manifest: dict, current_fingerprint: str) -> None:
    stored_fingerprint = manifest.get("source_fingerprint")
    if not isinstance(stored_fingerprint, str) or not stored_fingerprint:
        raise RuntimeError(
            "The active index has no source-document fingerprint; run ingest.py to rebuild it."
        )
    if stored_fingerprint != current_fingerprint:
        raise RuntimeError(
            "Source documents changed since the active index was built; "
            "run ingest.py to rebuild Chroma and BM25."
        )
