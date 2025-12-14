"""
Latency and Cost Monitoring Module.

Tracks response timing metrics and estimates costs based on token counts.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False


@dataclass
class LatencyMetrics:
    """Container for latency and cost metrics."""

    start_time: float = 0.0
    first_token_time: Optional[float] = None
    end_time: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0

    # Computed properties
    @property
    def time_to_first_token_ms(self) -> Optional[float]:
        """Time from start to first token in milliseconds."""
        if self.first_token_time is None:
            return None
        return (self.first_token_time - self.start_time) * 1000

    @property
    def total_latency_ms(self) -> Optional[float]:
        """Total response time in milliseconds."""
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000

    @property
    def tokens_per_second(self) -> Optional[float]:
        """Output tokens per second."""
        if self.end_time is None or self.first_token_time is None:
            return None
        duration = self.end_time - self.first_token_time
        if duration <= 0:
            return None
        return self.output_tokens / duration


class LatencyMonitor:
    """
    Monitor for tracking LLM response latency and estimating costs.

    Attributes:
        cost_per_input_token: Cost per input token (default: 0 for local).
        cost_per_output_token: Cost per output token (default: 0 for local).
    """

    def __init__(
        self,
        cost_per_input_token: float = 0.0,
        cost_per_output_token: float = 0.0,
        encoding_name: str = "cl100k_base"
    ):
        """
        Initialize the latency monitor.

        Args:
            cost_per_input_token: Cost per input token in USD.
            cost_per_output_token: Cost per output token in USD.
            encoding_name: Tiktoken encoding name for token counting.
        """
        self.cost_per_input_token = cost_per_input_token
        self.cost_per_output_token = cost_per_output_token
        self._encoding_name = encoding_name
        self._encoder = None

    def _get_encoder(self):
        """Lazy load the tiktoken encoder."""
        if self._encoder is None and TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.get_encoding(self._encoding_name)
            except Exception:
                self._encoder = None
        return self._encoder

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in a text string.

        Args:
            text: The text to count tokens for.

        Returns:
            Number of tokens (approximate if tiktoken unavailable).
        """
        encoder = self._get_encoder()
        if encoder is not None:
            return len(encoder.encode(text))
        # Fallback: rough estimate (1 token ≈ 4 characters)
        return len(text) // 4

    def start_timer(self) -> LatencyMetrics:
        """
        Start a new latency measurement.

        Returns:
            A new LatencyMetrics instance with start time set.
        """
        return LatencyMetrics(start_time=time.perf_counter())

    def record_first_token(self, metrics: LatencyMetrics) -> None:
        """
        Record the time of first token arrival.

        Args:
            metrics: The metrics instance to update.
        """
        if metrics.first_token_time is None:
            metrics.first_token_time = time.perf_counter()

    def record_completion(
        self,
        metrics: LatencyMetrics,
        input_text: str,
        output_text: str
    ) -> None:
        """
        Record completion of response and count tokens.

        Args:
            metrics: The metrics instance to update.
            input_text: The input prompt text.
            output_text: The generated output text.
        """
        metrics.end_time = time.perf_counter()
        metrics.input_tokens = self.count_tokens(input_text)
        metrics.output_tokens = self.count_tokens(output_text)

    def estimate_cost(self, metrics: LatencyMetrics) -> float:
        """
        Estimate the cost of a request.

        Args:
            metrics: The metrics with token counts.

        Returns:
            Estimated cost in USD.
        """
        input_cost = metrics.input_tokens * self.cost_per_input_token
        output_cost = metrics.output_tokens * self.cost_per_output_token
        return input_cost + output_cost

    def to_dict(self, metrics: LatencyMetrics) -> dict:
        """
        Convert metrics to a dictionary for JSON serialization.

        Args:
            metrics: The metrics instance.

        Returns:
            Dictionary with all metrics.
        """
        return {
            "time_to_first_token_ms": metrics.time_to_first_token_ms,
            "total_latency_ms": metrics.total_latency_ms,
            "tokens_per_second": metrics.tokens_per_second,
            "input_tokens": metrics.input_tokens,
            "output_tokens": metrics.output_tokens,
            "estimated_cost_usd": self.estimate_cost(metrics),
        }


def calculate_response_latency(
    request_timestamp: str,
    response_timestamp: str
) -> float:
    """
    Calculate latency between request and response timestamps.

    Args:
        request_timestamp: ISO format timestamp of request.
        response_timestamp: ISO format timestamp of response.

    Returns:
        Latency in milliseconds.
    """
    from datetime import datetime

    # Parse ISO timestamps
    request_time = datetime.fromisoformat(
        request_timestamp.replace("Z", "+00:00")
    )
    response_time = datetime.fromisoformat(
        response_timestamp.replace("Z", "+00:00")
    )

    # Calculate difference in milliseconds
    delta = response_time - request_time
    return delta.total_seconds() * 1000
