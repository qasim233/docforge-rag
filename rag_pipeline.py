"""Top-level RAG pipeline orchestrator coordinating retrieval, generation, and memory."""

from app.deps import get_memory_manager
from generation.answer import build_agent, build_chain


def ask(question: str) -> str:
    """Run the grounded RAG chain for a question and record the exchange in memory."""
    answer = build_chain().invoke({"question": question})
    get_memory_manager().record_exchange(question, answer)
    return answer


def reset_memory() -> None:
    """Clear in-memory session state."""
    get_memory_manager().reset()


__all__ = ["ask", "build_agent", "build_chain", "reset_memory"]
