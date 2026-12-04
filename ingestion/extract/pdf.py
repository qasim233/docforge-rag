"""Page-level PDF text extraction."""

from collections import deque
import re

import pdfplumber

from ingestion.extract.common import clean_text

_HEADING_RE = re.compile(r"^\d+(?:\.\d+){1,4}\.?\s+[A-Z]")
_MAX_HEADING_LENGTH = 100


def _is_heading(line: str) -> bool:
    return len(line) <= _MAX_HEADING_LENGTH and bool(_HEADING_RE.match(line))


def extract_pdf_pages(
    filepath: str,
) -> list[tuple[str, int, str | None]]:
    segments: list[tuple[str, int, str | None]] = []
    current_heading: str | None = None
    recent_headers: deque[str] = deque(maxlen=2)

    with pdfplumber.open(filepath) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            text = clean_text(page.extract_text(x_tolerance=2) or "")
            if not text:
                continue

            lines = text.splitlines()
            first_line = lines[0]
            is_repeated_header = first_line in recent_headers
            is_duplicate_heading_on_page = _is_heading(first_line) and first_line in lines[1:]
            if is_repeated_header or is_duplicate_heading_on_page:
                lines = lines[1:]
            recent_headers.append(first_line)

            if not lines:
                continue

            segment_heading = current_heading
            segment_lines: list[str] = []

            for line in lines:
                if _is_heading(line):
                    segment_text = "\n".join(segment_lines).strip()
                    if segment_text:
                        segments.append((segment_text, page_number, segment_heading))
                    current_heading = line
                    segment_heading = line
                    segment_lines = [line]
                else:
                    segment_lines.append(line)

            segment_text = "\n".join(segment_lines).strip()
            if segment_text:
                segments.append((segment_text, page_number, segment_heading))

    return segments
