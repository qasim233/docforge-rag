import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ingestion.source_fingerprint import (
    source_documents_fingerprint,
    validate_source_fingerprint,
)
from retrieval.search import get_retrievers


class SourceFingerprintTests(unittest.TestCase):
    def test_fingerprint_tracks_supported_top_level_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "report.md"
            source.write_text("first version", encoding="utf-8")
            initial = source_documents_fingerprint(root)

            (root / "ignored.csv").write_text("not indexed", encoding="utf-8")
            nested = root / "nested"
            nested.mkdir()
            (nested / "ignored.pdf").write_bytes(b"not indexed")
            self.assertEqual(source_documents_fingerprint(root), initial)

            source.write_text("updated version", encoding="utf-8")
            self.assertNotEqual(source_documents_fingerprint(root), initial)

    def test_missing_source_directory_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing = Path(temporary_directory) / "missing"
            with self.assertRaises(FileNotFoundError):
                source_documents_fingerprint(missing)

    def test_manifest_must_match_current_sources(self):
        validate_source_fingerprint({"source_fingerprint": "current"}, "current")
        with self.assertRaisesRegex(RuntimeError, "run ingest.py"):
            validate_source_fingerprint({}, "current")
        with self.assertRaisesRegex(RuntimeError, "changed since"):
            validate_source_fingerprint({"source_fingerprint": "old"}, "current")

    def test_readme_explains_reindexing_after_source_changes(self):
        readme = Path(__file__).resolve().parents[1] / "README.md"
        text = readme.read_text(encoding="utf-8")
        self.assertIn("Re-run `python ingest.py`", text)
        self.assertIn("different sources", text)
        self.assertIn("A running app detects a rebuilt index manifest", text)

    def test_retriever_cache_key_tracks_source_and_manifest_changes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "index_manifest.json"
            manifest.write_bytes(b"manifest one")
            settings = SimpleNamespace(index_manifest_path=manifest, data_dir=root)
            with (
                patch("retrieval.search.settings", settings),
                patch(
                    "retrieval.search.source_documents_fingerprint",
                    side_effect=["source one", "source one", "source two"],
                ),
                patch("retrieval.search._get_retrievers") as cached_retrievers,
            ):
                get_retrievers()
                manifest.write_bytes(b"manifest two")
                get_retrievers()
                get_retrievers()

            expected_calls = [
                ("source one", hashlib.sha256(b"manifest one").hexdigest()),
                ("source one", hashlib.sha256(b"manifest two").hexdigest()),
                ("source two", hashlib.sha256(b"manifest two").hexdigest()),
            ]
            self.assertEqual(
                [call.args for call in cached_retrievers.call_args_list],
                expected_calls,
            )


if __name__ == "__main__":
    unittest.main()
