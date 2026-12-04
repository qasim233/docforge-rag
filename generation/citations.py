"""Citation parsing and source-reference formatting."""

import re

from langchain_core.documents import Document

_CITATION_PATTERN = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_AUDIT_SECTION_HEADINGS = {
    "Citation verification warnings:",
    "### Answer assessment (heuristic)",
}


def _answer_without_audit_sections(answer: str) -> str:
    lines = []
    for line in answer.splitlines():
        if line.strip() in _AUDIT_SECTION_HEADINGS:
            break
        lines.append(line)
    return "\n".join(lines)


def citation_claims(answer: str) -> list[tuple[str, list[int]]]:
    claims: list[tuple[str, list[int]]] = []
    text = _answer_without_audit_sections(answer)
    for segment in re.split(r"(?<=[.!?])\s+|\n+", text):
        if segment.lstrip().startswith("#"):
            continue

        citations = list(
            dict.fromkeys(
                int(number)
                for match in _CITATION_PATTERN.finditer(segment)
                for number in match.group(1).split(",")
            )
        )
        claim = _CITATION_PATTERN.sub("", segment)
        claim = re.sub(r"\s+([.!?;:,])", r"\1", claim).strip(" \t-*")
        if not claim.strip(" \t-*.,;:!?"):
            if citations and claims:
                claims[-1][1].extend(
                    citation for citation in citations if citation not in claims[-1][1]
                )
            continue
        claims.append((claim, citations))
    return claims


def citation_numbers(answer: str) -> list[int]:
    return list(
        dict.fromkeys(
            citation
            for _, citations in citation_claims(answer)
            for citation in citations
        )
    )


def format_citation_sources(answer: str, documents: list[Document]) -> str:
    references = []
    for citation in citation_numbers(answer):
        if citation < 1 or citation > len(documents):
            continue
        metadata = documents[citation - 1].metadata
        source = metadata.get("source_document") or metadata.get("source") or "Unknown source"
        details = []
        page = metadata.get("page")
        if page is not None:
            details.append(f"page {page}")
        heading = metadata.get("section_heading")
        if heading:
            details.append(str(heading))
        location = f" ({'; '.join(details)})" if details else ""
        references.append(f"- [{citation}] {source}{location}")
    if not references:
        return ""
    return "### Sources\n" + "\n".join(references)


def is_supported_verdict(verdict: str) -> bool:
    """Accept the requested verdict with harmless terminal punctuation only."""
    return verdict.strip().upper().rstrip(".!") == "SUPPORTED"
