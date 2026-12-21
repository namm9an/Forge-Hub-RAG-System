"""Synthetic retrieval candidates and deterministic offline scoring."""
import re

from app.schemas import SearchResultItem


def candidate(content, chunk_id="chunk-one"):
    return SearchResultItem(
        chunk_id=chunk_id, document_id="document-one", filename="raft.pdf",
        page_number=1, score=0.02, dense_score=0.8, rerank_score=0.9,
        content=content,
    )


def score_sentence_relevance(sentence: str, query: str) -> float:
    """
    Scores lexical and term coverage between an individual sentence and the query.
    Provides deterministic scores without loading neural models.
    """
    s_tokens = set(re.findall(r"\w+", sentence.lower()))
    q_tokens = set(re.findall(r"\w+", query.lower()))

    # Remove generic English stop words for sharper discrimination
    stop_words = {
        "a", "an", "the", "in", "on", "of", "to", "for", "with", "at", "by", "from",
        "and", "or", "is", "are", "was", "were", "be", "been", "this", "that", "it",
        "what", "how", "why", "when", "where", "which", "who", "does", "do", "did"
    }
    q_content = q_tokens - stop_words
    if not q_content:
        q_content = q_tokens

    if not q_content or not s_tokens:
        return 0.0

    overlap = q_content.intersection(s_tokens)
    if not overlap:
        return 0.0

    # Overlap ratio relative to content query terms
    coverage = len(overlap) / len(q_content)
    # Density in sentence
    density = len(overlap) / len(s_tokens)
    return round((0.7 * coverage) + (0.3 * density), 4)
