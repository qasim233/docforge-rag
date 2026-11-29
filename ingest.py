"""CLI entry point for the modular document ingestion pipeline."""

from app.config import settings
from ingestion.chunk import split_documents
from ingestion.extract import load_documents
from ingestion.worker import create_indexes


def main() -> None:
    """Load source documents, chunk them, and build Chroma + BM25 indexes."""
    documents = load_documents(str(settings.data_dir))
    chunks = split_documents(
        documents,
        strategy=settings.chunking_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        similarity_threshold=settings.semantic_similarity_threshold,
    )
    create_indexes(chunks)
    print(f"Ingestion complete; indexed chunks are stored under {settings.chroma_dir}")


if __name__ == "__main__":
    main()
