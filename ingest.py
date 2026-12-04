"""CLI entry point for the modular document ingestion pipeline."""

from ingestion.worker import run_ingestion


def main() -> None:
    """Load source documents, chunk them, and build Chroma + BM25 indexes."""
    run_ingestion()


if __name__ == "__main__":
    main()
