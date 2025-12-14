"""
Optional Local LLM Judge Module.

Uses a local LLM (Phi-3 or Llama) as a secondary judge when
NLI detects contradictions or low relevance scores.
Only triggered when needed to save resources.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class JudgeVerdict:
    """Result from the LLM judge."""

    claim: str
    verdict: str  # hallucination, accurate, uncertain
    reasoning: str
    confidence: float


class LocalLLMJudge:
    """
    Optional secondary evaluator using a local LLM.

    Only invoked when:
    - NLI detects a contradiction
    - Relevance score is very low
    """

    def __init__(
        self,
        ollama_base_url: str = "http://localhost:11434",
        model: str = "phi3"
    ):
        """
        Initialize the local LLM judge.

        Args:
            ollama_base_url: Base URL for Ollama server.
            model: Model name to use (phi3, llama3.1, etc).
        """
        self.ollama_base_url = ollama_base_url
        self.model = model

    async def verify_claim(
        self,
        claim: str,
        context: str
    ) -> JudgeVerdict:
        """
        Use LLM to verify a disputed claim.

        Args:
            claim: The claim to verify.
            context: The context to check against.

        Returns:
            JudgeVerdict with LLM's assessment.
        """
        import httpx

        prompt = f"""You are a fact-checker. Determine if the following claim is supported by the given context.

CONTEXT:
{context[:1500]}

CLAIM:
{claim}

Respond in exactly this format:
VERDICT: [hallucination|accurate|uncertain]
REASONING: [one sentence explanation]
CONFIDENCE: [0.0-1.0]"""

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False
                    }
                )
                response.raise_for_status()

                result = response.json()
                output = result.get("response", "")

                # Parse the structured output
                return self._parse_verdict(claim, output)

        except Exception as e:
            # Fallback if LLM is unavailable
            return JudgeVerdict(
                claim=claim,
                verdict="uncertain",
                reasoning=f"LLM unavailable: {str(e)}",
                confidence=0.0
            )

    def _parse_verdict(self, claim: str, output: str) -> JudgeVerdict:
        """
        Parse the LLM's structured output.

        Args:
            claim: The original claim.
            output: The LLM's response text.

        Returns:
            Parsed JudgeVerdict.
        """
        lines = output.strip().split("\n")

        verdict = "uncertain"
        reasoning = "Could not parse response"
        confidence = 0.5

        for line in lines:
            line = line.strip()
            if line.startswith("VERDICT:"):
                v = line.replace("VERDICT:", "").strip().lower()
                if v in ["hallucination", "accurate", "uncertain"]:
                    verdict = v
            elif line.startswith("REASONING:"):
                reasoning = line.replace("REASONING:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                try:
                    confidence = float(
                        line.replace("CONFIDENCE:", "").strip()
                    )
                    confidence = max(0.0, min(1.0, confidence))
                except ValueError:
                    pass

        return JudgeVerdict(
            claim=claim,
            verdict=verdict,
            reasoning=reasoning,
            confidence=confidence
        )
