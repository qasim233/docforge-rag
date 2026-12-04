import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from generation.answer import audit_citations
from generation.citations import (
    citation_claims,
    format_citation_sources,
    is_supported_verdict,
)
from retrieval.context import format_context


class CitationParsingTests(unittest.TestCase):
    def test_citation_after_sentence_punctuation_attaches_to_previous_claim(self):
        self.assertEqual(
            citation_claims("First factual sentence. [1]"),
            [("First factual sentence.", [1])],
        )

    def test_each_sentence_requires_its_own_citation(self):
        self.assertEqual(
            citation_claims("First factual sentence. Second factual sentence [1]."),
            [
                ("First factual sentence.", []),
                ("Second factual sentence.", [1]),
            ],
        )

    def test_grouped_citations_are_parsed(self):
        self.assertEqual(
            citation_claims("A supported claim [1, 2]."),
            [("A supported claim.", [1, 2])],
        )

    def test_appended_audit_sections_are_not_claims(self):
        answer = (
            "A supported claim [1].\n\n"
            "Citation verification warnings:\n"
            "- Claim has no citation: A supported claim.\n\n"
            "### Answer assessment (heuristic)\n"
            "- Citation coverage: 0%"
        )
        self.assertEqual(citation_claims(answer), [("A supported claim.", [1])])

    def test_sources_include_document_page_and_section(self):
        answer = "Architecture is multi-tier [1, 2]."
        documents = [
            Document(
                page_content="",
                metadata={
                    "source_document": "architecture.pdf",
                    "page": 36,
                    "section_heading": "Architecture",
                },
            ),
            Document(
                page_content="",
                metadata={"source": "overview.md"},
            ),
        ]
        self.assertEqual(
            format_citation_sources(answer, documents),
            "### Sources\n"
            "- [1] architecture.pdf (page 36; Architecture)\n"
            "- [2] overview.md",
        )

    def test_context_contains_page_metadata(self):
        document = Document(
            page_content="Evidence text",
            metadata={"source_document": "architecture.pdf", "page": 36},
        )
        self.assertIn("Page: 36", format_context([document]))

    def test_verdict_accepts_terminal_punctuation_but_not_explanations(self):
        self.assertTrue(is_supported_verdict("SUPPORTED."))
        self.assertTrue(is_supported_verdict(" supported! "))
        self.assertFalse(is_supported_verdict("UNSUPPORTED"))
        self.assertFalse(is_supported_verdict("SUPPORTED because ..."))

    def test_audit_counts_claims_without_reauditing_warning_text(self):
        answer = (
            "First factual sentence. Second factual sentence [1]. "
            "Third factual sentence. [1]\n\n"
            "Citation verification warnings:\n"
            "- Claim has no citation: First factual sentence."
        )
        document = Document(page_content="Evidence", metadata={})
        with patch("generation.answer._judge_citation_claim", return_value=True):
            audit = audit_citations(answer, [document], "question")
        self.assertEqual(audit.total_claims, 3)
        self.assertEqual(audit.verified_claims, 2)
        self.assertEqual(audit.warnings, ["Claim has no citation: First factual sentence."])


if __name__ == "__main__":
    unittest.main()
