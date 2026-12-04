"""Read-only retrieval evaluation for the configured Docforge indexes."""

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from generation.answer import retrieval_confidence
from retrieval.search import HybridRetriever, get_retrievers

OUTPUT_PATH = Path(r"C:\tmp\eval_baseline.txt")

QUESTIONS = (
    (
        "Q1",
        "When a student submits an application with supporting documents (e.g., transcripts), walk through the full flow. Which components are involved, where are the files and their metadata each stored, and what happens after the application record is created?",
        (
            ("signed upload URL", "literal"),
            ("application_documents", "literal"),
            ("background job to verify files", "literal"),
            (
                r"meta-?\s*data and references are stored in PostgreSQL",
                "regex",
            ),
            ("Celery / RQ / Sidekiq", "literal"),
        ),
    ),
    (
        "Q2",
        "Which CI provider does the project use, and what is its pipeline YAML?",
        (),
    ),
    (
        "Q3",
        "What is the LLM Inference Service prevented from doing?",
        (("no direct answers on assessments", "literal"),),
    ),
    (
        "Q4",
        "What does the Mock exam flow store in Redis, and what happens after the user submits answers?",
        (
            ("lock questions / session state in Redis", "literal"),
            ("scoring task enqueued", "literal"),
        ),
    ),
)


def _normalize_hyphenated_line_breaks(text: str) -> str:
    return re.sub(r"(?<=\w)-(?=\s)\s*(?=\w)", "", text)


def _compile_phrase(phrase: str, kind: str) -> re.Pattern[str]:
    if kind == "regex":
        pattern = phrase
    else:
        pattern = r"\s+".join(re.escape(part) for part in phrase.split())
    return re.compile(pattern, re.IGNORECASE)


def _render_question_result(
    question_id: str,
    question: str,
    gold_phrases: tuple[tuple[str, str], ...],
    retriever: HybridRetriever,
) -> tuple[str, bool, str, float]:
    documents = retriever.invoke(question)
    confidence = retrieval_confidence(documents)
    lines = [
        f"{question_id}: {question}",
        f"retrieval_confidence={confidence!r}",
        "final_context_chunks:",
    ]

    for rank, document in enumerate(documents, start=1):
        metadata = document.metadata
        if "chunk_id" not in metadata:
            raise RuntimeError(f"{question_id} result at rank {rank} has no chunk_id")
        if "rerank_score" not in metadata:
            raise RuntimeError(f"{question_id} result at rank {rank} has no rerank_score")
        lines.append(
            "  "
            f"rank={rank} "
            f"chunk_id={metadata['chunk_id']} "
            f"source={metadata.get('source_document') or metadata.get('source', 'unknown')} "
            f"page={metadata.get('page')} "
            f"section={metadata.get('section_heading') or 'Not specified'} "
            f"rerank_score={float(metadata['rerank_score'])!r}"
        )

    phrase_results = []
    if not gold_phrases:
        lines.append("gold_phrases=none")
    for phrase, kind in gold_phrases:
        pattern = _compile_phrase(phrase, kind)
        matching_ids = [
            str(document.metadata["chunk_id"])
            for document in documents
            if pattern.search(_normalize_hyphenated_line_breaks(document.page_content))
        ]
        phrase_results.append((phrase, matching_ids))
        found = "FOUND" if matching_ids else "NOT FOUND"
        lines.append(f"gold_phrase={phrase!r} result={found} chunk_ids={matching_ids}")

    if question_id == "Q1":
        passed = sum(bool(ids) for _, ids in phrase_results) >= 4
        lines.append("pass_criterion=at least 4 of 5 gold phrases found in final context")
        action = "not evaluated"
    elif question_id == "Q2":
        action = "REFUSE" if not documents else "ANSWER (would invoke the LLM)"
        top_score = (
            float(documents[0].metadata["rerank_score"]) if documents else None
        )
        lines.append(f"top_rerank_score={top_score!r}")
        lines.append(
            "gate=REFUSE only when the final retrieved-document list is empty"
        )
        lines.append(f"pipeline_action={action}")
        passed = action == "REFUSE"
        lines.append("pass_criterion=the insufficient-evidence question is refused")
    elif question_id == "Q3":
        passed = bool(phrase_results[0][1])
        lines.append("pass_criterion=gold phrase present in final context")
        action = "not evaluated"
    else:
        passed = all(bool(ids) for _, ids in phrase_results)
        lines.append("pass_criterion=both gold phrases present in final context")
        action = "not evaluated"

    lines.append(f"result={'PASS' if passed else 'FAIL'}")
    return "\n".join(lines), passed, action, confidence


def main() -> None:
    _, _, retriever = get_retrievers()
    report_lines = [
        "Docforge read-only retrieval evaluation",
        f"configured_embedding_model={settings.embedding_model}",
        f"configured_reranker_model={settings.reranker_model}",
        "llm_invocation=not performed",
        "index_writes=not performed",
        "Q2 PASS criterion: the existing empty-results gate must refuse.",
        "",
    ]
    summary = []

    for question_id, question, gold_phrases in QUESTIONS:
        result, passed, action, confidence = _render_question_result(
            question_id,
            question,
            gold_phrases,
            retriever,
        )
        report_lines.extend((result, ""))
        summary.append(
            (
                question_id,
                "none" if not gold_phrases else f"{sum(1 for _ in gold_phrases)} phrases",
                action,
                confidence,
                "PASS" if passed else "FAIL",
            )
        )

    report_lines.append("Summary")
    report_lines.append("question | gold phrases | pipeline action | retrieval_confidence | result")
    for row in summary:
        report_lines.append(" | ".join(str(value) for value in row))

    report = "\n".join(report_lines) + "\n"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
