"""Shared text normalization for document extractors."""

import re

_SQL_DDL_MARKER = re.compile(
    r"\b(?:CREATE\s+(?:TABLE|EXTENSION|TRIGGER)|CREATE\s+OR\s+REPLACE\s+FUNCTION|"
    r"PRIMARY\s+KEY|FOREIGN\s+KEY|REFERENCES|UUID|VARCHAR|JSONB|TIMESTAMP|"
    r"TIMESTAMPTZ|SERIAL|NOT\s+NULL|DEFAULT|CURRENT_TIMESTAMP)\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line for line in text.split("\n") if not re.fullmatch(r"\d{1,3}", line)]
    if not lines:
        return ""

    cleaned_lines = [lines[0]]
    for line in lines[1:]:
        previous = cleaned_lines[-1]
        if not previous or not line:
            cleaned_lines.append(line)
            continue

        if re.search(r"[a-z]-$", previous) and re.match(r"[a-z]", line):
            cleaned_lines[-1] = previous[:-1] + line
            continue

        if _can_join_soft_wrapped_line(previous, line):
            cleaned_lines[-1] = f"{previous} {line}"
        else:
            cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_sql_ddl_line(line: str) -> bool:
    return bool(_SQL_DDL_MARKER.search(line) and any(char in line for char in ",()"))


def _can_join_soft_wrapped_line(previous: str, following: str) -> bool:
    if not following[0].islower():
        return False
    if previous.startswith("--"):
        return False
    if previous.endswith((".", ":", ";", "!", "?", ")", "(", "-", "–", "•")):
        return False
    if re.search(r"(?:[•–-]|\d+[.)])\s*$", previous):
        return False
    if re.match(r"(?:[•–-]|\d+[.)])(?:\s|$)", following):
        return False
    if _is_sql_ddl_line(previous) or _is_sql_ddl_line(following):
        return False
    return True
