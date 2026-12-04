import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.extract.pdf import _is_heading, extract_pdf_pages


class _FakePage:
    def __init__(self, text: str):
        self._text = text

    def extract_text(self, x_tolerance: int = 2) -> str:
        return self._text


class _FakePdf:
    def __init__(self, pages: list[str]):
        self.pages = [_FakePage(text) for text in pages]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class PdfExtractionTests(unittest.TestCase):
    def test_heading_detection_excludes_numbered_list_items(self):
        self.assertTrue(_is_heading("3.1.3 Interaction patterns"))
        self.assertTrue(_is_heading("3.2 Design Models"))
        self.assertFalse(_is_heading("1. Search flow: Frontend -> Backend"))
        self.assertFalse(_is_heading("2. Submit application: Frontend uploads files"))
        self.assertFalse(_is_heading("3. System Overview"))
        self.assertFalse(_is_heading("3.2.1.1 " + "A" * 100))

    def test_heading_persists_splits_and_strips_repeated_running_header(self):
        pages = [
            "Title Page\nUniSphere Report",
            "3. System Overview\n3.1 Architectural Design\nIntro text.",
            "3. System Overview\nContinued intro.\n3.1.2 Deployment\nDeploy body.",
            "3. System Overview\n3.1.3 Interaction patterns\n1. Search flow: details\n3.2 Design Models\nModel body.",
        ]
        with patch("ingestion.extract.pdf.pdfplumber.open", return_value=_FakePdf(pages)):
            segments = extract_pdf_pages("dummy.pdf")

        self.assertEqual(
            segments,
            [
                ("Title Page\nUniSphere Report", 1, None),
                ("3. System Overview", 2, None),
                ("3.1 Architectural Design\nIntro text.", 2, "3.1 Architectural Design"),
                ("Continued intro.", 3, "3.1 Architectural Design"),
                ("3.1.2 Deployment\nDeploy body.", 3, "3.1.2 Deployment"),
                ("3.1.3 Interaction patterns\n1. Search flow: details", 4, "3.1.3 Interaction patterns"),
                ("3.2 Design Models\nModel body.", 4, "3.2 Design Models"),
            ],
        )

    def test_architecture_layers_keep_word_spacing(self):
        data_dir = Path(__file__).resolve().parents[1] / "data"
        reports = (
            "F25-113-D-UniSphere.pdf",
            "FYP1-FinalReport-F25-113-D-UniSphere.pdf",
            "FYP1-MidReport-F25-113-D-UniSphere.pdf",
        )
        for report in reports:
            with self.subTest(report=report):
                pages = extract_pdf_pages(str(data_dir / report))
                architecture = next(
                    (
                        text
                        for text, _, _ in pages
                        if "multi-tier architecture" in text.casefold()
                    ),
                    "",
                )
                self.assertIn("Data / AI Services", architecture)
                self.assertIn("because it separates concerns", architecture)


if __name__ == "__main__":
    unittest.main()
