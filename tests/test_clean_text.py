import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.extract.common import clean_text


def test_lowercase_hyphenation_is_joined():
    assert clean_text("meta-\ndata") == "metadata"


def test_uppercase_hyphenation_is_preserved():
    assert clean_text("Back-\nEnd") == "Back-\nEnd"
    assert clean_text("TCP-\nIP") == "TCP-\nIP"


def test_soft_wrapped_sentence_joins_but_bullet_and_heading_lines_stay_separate():
    assert clean_text("the service\nvalidates requests") == "the service validates requests"
    text = (
        "Lead line\n• first item\n- second item\n1. third item\n"
        "3.1.3 Interaction patterns\n\nnext paragraph"
    )
    assert clean_text(text) == text


def test_bare_page_number_is_removed():
    assert clean_text("First sentence.\n45\nNext sentence.") == "First sentence.\nNext sentence."


def test_sql_ddl_line_structure_is_preserved():
    sql = (
        "CREATE TABLE application_documents (\n"
        "id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),\n"
        "application_id UUID REFERENCES applications(id) ON DELETE CASCADE,\n"
        "file_name TEXT NOT NULL,\n"
        "created_at TIMESTAMP DEFAULT\n"
        "CURRENT_TIMESTAMP,\n"
        "updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n"
        ");"
    )
    assert clean_text(sql) == sql


if __name__ == "__main__":
    test_lowercase_hyphenation_is_joined()
    test_uppercase_hyphenation_is_preserved()
    test_soft_wrapped_sentence_joins_but_bullet_and_heading_lines_stay_separate()
    test_bare_page_number_is_removed()
    test_sql_ddl_line_structure_is_preserved()
    print("5 clean_text tests passed")
