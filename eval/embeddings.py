"""
Embedding-based Relevance and Completeness Evaluator.

Uses sentence-transformers (MiniLM) for semantic similarity scoring.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class RelevanceMetrics:
    """Container for relevance evaluation results."""

    query_answer_similarity: float
    answer_context_coverage: float
    missing_context_score: float
    individual_context_scores: List[float]


class EmbeddingEvaluator:
    """
    Evaluate response relevance and completeness using embeddings.

    Uses sentence-transformers/all-MiniLM-L6-v2 for fast, accurate
    semantic similarity scoring.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding evaluator.

        Args:
            model_name: Name of the sentence-transformers model.
        """
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazy load the embedding model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts into embeddings.

        Args:
            texts: List of texts to encode.

        Returns:
            Numpy array of embeddings.
        """
        model = self._load_model()
        return model.encode(texts, convert_to_numpy=True)

    def cosine_similarity(
        self,
        embedding_a: np.ndarray,
        embedding_b: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding_a: First embedding vector.
            embedding_b: Second embedding vector.

        Returns:
            Cosine similarity score (0 to 1).
        """
        # Normalize vectors
        norm_a = np.linalg.norm(embedding_a)
        norm_b = np.linalg.norm(embedding_b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        similarity = np.dot(embedding_a, embedding_b) / (norm_a * norm_b)
        # Clamp to [0, 1] range
        return float(max(0.0, min(1.0, similarity)))

    def evaluate_relevance(
        self,
        user_query: str,
        ai_response: str,
        context_chunks: List[str]
    ) -> RelevanceMetrics:
        """
        Evaluate the relevance and completeness of an AI response.

        Args:
            user_query: The user's question or message.
            ai_response: The AI's response.
            context_chunks: List of context chunks from vector DB.

        Returns:
            RelevanceMetrics with similarity scores.
        """
        # Encode all texts
        all_texts = [user_query, ai_response] + context_chunks
        embeddings = self.encode(all_texts)

        query_embedding = embeddings[0]
        response_embedding = embeddings[1]
        context_embeddings = embeddings[2:]

        # 1. Query-Answer Similarity
        query_answer_similarity = self.cosine_similarity(
            query_embedding,
            response_embedding
        )

        # 2. Answer-Context Coverage
        # How well does the answer cover the provided context?
        individual_scores = []
        for ctx_emb in context_embeddings:
            score = self.cosine_similarity(response_embedding, ctx_emb)
            individual_scores.append(score)

        if individual_scores:
            # Average of top-3 context matches
            sorted_scores = sorted(individual_scores, reverse=True)
            top_k = min(3, len(sorted_scores))
            answer_context_coverage = sum(sorted_scores[:top_k]) / top_k
        else:
            answer_context_coverage = 0.0

        # 3. Missing Context Score
        # What percentage of context wasn't addressed?
        if individual_scores:
            addressed_count = sum(1 for s in individual_scores if s > 0.5)
            missing_context_score = 1.0 - (addressed_count / len(individual_scores))
        else:
            missing_context_score = 1.0

        return RelevanceMetrics(
            query_answer_similarity=round(query_answer_similarity, 4),
            answer_context_coverage=round(answer_context_coverage, 4),
            missing_context_score=round(missing_context_score, 4),
            individual_context_scores=[round(s, 4) for s in individual_scores]
        )

    def to_dict(self, metrics: RelevanceMetrics) -> dict:
        """
        Convert metrics to dictionary for JSON serialization.

        Args:
            metrics: The relevance metrics.

        Returns:
            Dictionary representation.
        """
        return {
            "query_answer_similarity": metrics.query_answer_similarity,
            "answer_context_coverage": metrics.answer_context_coverage,
            "missing_context_score": metrics.missing_context_score,
        }


def extract_context_texts(context_data: dict) -> List[str]:
    """
    Extract text content from context vectors JSON.

    Args:
        context_data: The parsed context vectors JSON.

    Returns:
        List of text strings from context chunks.
    """
    texts = []

    # Handle nested structure: data -> vector_data -> text
    if "data" in context_data:
        vector_data = context_data["data"].get("vector_data", [])
    elif "vector_data" in context_data:
        vector_data = context_data["vector_data"]
    else:
        vector_data = []

    for chunk in vector_data:
        text = chunk.get("text", "")
        if text:
            texts.append(text)

    return texts
