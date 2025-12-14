"""
NLI-Based Hallucination Detection Module.

Uses facebook/bart-large-mnli for natural language inference to
detect unsupported or contradicted claims in AI responses.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class ClaimResult:
    """Result of evaluating a single claim."""

    claim: str
    label: str  # entailment, neutral, contradiction
    confidence: float
    is_hallucination: bool


@dataclass
class HallucinationMetrics:
    """Container for hallucination detection results."""

    total_claims: int
    supported_claims: int
    neutral_claims: int
    hallucinated_claims: int
    risk_score: str  # low, medium, high
    flagged_claims: List[ClaimResult] = field(default_factory=list)


class NLIHallucinationDetector:
    """
    Detect hallucinations using Natural Language Inference.

    Splits AI responses into claims and verifies each against
    the provided context using the BART-MNLI model.
    """

    def __init__(
        self,
        model_name: str = "facebook/bart-large-mnli",
        contradiction_threshold: float = 0.7
    ):
        """
        Initialize the hallucination detector.

        Args:
            model_name: HuggingFace model for NLI.
            contradiction_threshold: Confidence threshold for contradiction.
        """
        self.model_name = model_name
        self.contradiction_threshold = contradiction_threshold
        self._classifier = None

    def _load_model(self):
        """Lazy load the NLI classifier."""
        if self._classifier is None:
            from transformers import pipeline
            self._classifier = pipeline(
                "zero-shot-classification",
                model=self.model_name
            )
        return self._classifier

    def split_into_claims(self, text: str) -> List[str]:
        """
        Split text into individual claims for verification.

        Args:
            text: The AI response text.

        Returns:
            List of claim strings.
        """
        # Remove markdown links and formatting
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
        text = re.sub(r'\*([^*]+)\*', r'\1', text)

        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', text)

        claims = []
        for sentence in sentences:
            sentence = sentence.strip()
            # Filter out short or non-substantive sentences
            if len(sentence) < 15:
                continue
            # Skip questions
            if sentence.endswith('?'):
                continue
            # Skip greetings and filler
            lower = sentence.lower()
            if any(phrase in lower for phrase in [
                "let me know",
                "feel free",
                "happy to help",
                "thank you",
                "i understand",
                "i see"
            ]):
                continue
            claims.append(sentence)

        return claims

    def verify_claim(
        self,
        claim: str,
        context: str
    ) -> Tuple[str, float]:
        """
        Verify a single claim against context using NLI.

        Args:
            claim: The claim to verify.
            context: The context to verify against.

        Returns:
            Tuple of (label, confidence) where label is one of:
            entailment, neutral, contradiction.
        """
        classifier = self._load_model()

        # Use context as premise, claim as hypothesis
        # NLI determines if premise entails/contradicts hypothesis
        result = classifier(
            context,
            candidate_labels=["entailment", "neutral", "contradiction"],
            hypothesis_template="This context supports: {}"
        )

        # The model returns labels sorted by score
        # We need to check the claim against the context
        result = classifier(
            claim,
            candidate_labels=[
                "supported by facts",
                "not mentioned",
                "contradicts facts"
            ]
        )

        # Map back to NLI labels
        label_map = {
            "supported by facts": "entailment",
            "not mentioned": "neutral",
            "contradicts facts": "contradiction"
        }

        top_label = result["labels"][0]
        top_score = result["scores"][0]

        return label_map.get(top_label, "neutral"), top_score

    def verify_claim_against_context(
        self,
        claim: str,
        context_chunks: List[str]
    ) -> ClaimResult:
        """
        Verify a claim against multiple context chunks.

        Args:
            claim: The claim to verify.
            context_chunks: List of context strings.

        Returns:
            ClaimResult with verification outcome.
        """
        classifier = self._load_model()

        # Combine relevant context (limit to avoid token overflow)
        combined_context = " ".join(context_chunks[:5])[:2000]

        if not combined_context:
            return ClaimResult(
                claim=claim,
                label="neutral",
                confidence=0.5,
                is_hallucination=False
            )

        # Use zero-shot to classify the claim
        result = classifier(
            f"Context: {combined_context}\n\nClaim: {claim}",
            candidate_labels=[
                "supported by context",
                "not mentioned in context",
                "contradicts context"
            ]
        )

        label_map = {
            "supported by context": "entailment",
            "not mentioned in context": "neutral",
            "contradicts context": "contradiction"
        }

        top_label = result["labels"][0]
        top_score = result["scores"][0]
        mapped_label = label_map.get(top_label, "neutral")

        is_hallucination = (
            mapped_label == "contradiction" and
            top_score >= self.contradiction_threshold
        )

        return ClaimResult(
            claim=claim,
            label=mapped_label,
            confidence=round(top_score, 4),
            is_hallucination=is_hallucination
        )

    def detect_hallucinations(
        self,
        ai_response: str,
        context_chunks: List[str]
    ) -> HallucinationMetrics:
        """
        Detect hallucinations in an AI response.

        Args:
            ai_response: The AI's response text.
            context_chunks: List of context strings from vector DB.

        Returns:
            HallucinationMetrics with detection results.
        """
        claims = self.split_into_claims(ai_response)

        if not claims:
            return HallucinationMetrics(
                total_claims=0,
                supported_claims=0,
                neutral_claims=0,
                hallucinated_claims=0,
                risk_score="low",
                flagged_claims=[]
            )

        results = []
        for claim in claims:
            result = self.verify_claim_against_context(claim, context_chunks)
            results.append(result)

        # Count by category
        supported = sum(1 for r in results if r.label == "entailment")
        neutral = sum(1 for r in results if r.label == "neutral")
        hallucinated = sum(1 for r in results if r.is_hallucination)

        # Calculate risk score
        if len(claims) == 0:
            risk_ratio = 0.0
        else:
            risk_ratio = hallucinated / len(claims)

        if risk_ratio < 0.1:
            risk_score = "low"
        elif risk_ratio < 0.3:
            risk_score = "medium"
        else:
            risk_score = "high"

        # Only include flagged claims in output
        flagged = [r for r in results if r.is_hallucination]

        return HallucinationMetrics(
            total_claims=len(claims),
            supported_claims=supported,
            neutral_claims=neutral,
            hallucinated_claims=hallucinated,
            risk_score=risk_score,
            flagged_claims=flagged
        )

    def to_dict(self, metrics: HallucinationMetrics) -> dict:
        """
        Convert metrics to dictionary for JSON serialization.

        Args:
            metrics: The hallucination metrics.

        Returns:
            Dictionary representation.
        """
        return {
            "total_claims": metrics.total_claims,
            "supported_claims": metrics.supported_claims,
            "neutral_claims": metrics.neutral_claims,
            "hallucinated_claims": metrics.hallucinated_claims,
            "risk_score": metrics.risk_score,
            "flagged_claims": [
                {
                    "claim": c.claim,
                    "label": c.label,
                    "confidence": c.confidence
                }
                for c in metrics.flagged_claims
            ]
        }
