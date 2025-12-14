"""
Async Evaluation Event Queue.

Non-blocking fan-out pattern for parallel evaluation execution.
Does not block the main response stream.
"""

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, Optional
from datetime import datetime


@dataclass
class EvaluationTask:
    """A task to be processed by the evaluation bus."""

    task_id: str
    chat_id: int
    turn_id: int
    user_query: str
    ai_response: str
    context_chunks: List[str]
    request_timestamp: str
    response_timestamp: str
    created_at: datetime


@dataclass
class EvaluationResult:
    """Result from an evaluation task."""

    task_id: str
    chat_id: int
    turn_id: int
    evaluator_name: str
    result: Dict[str, Any]
    processing_time_ms: float


class EvaluationBus:
    """
    Async event bus for non-blocking evaluation processing.

    Uses asyncio.Queue with fan-out pattern to run multiple
    evaluators in parallel without blocking response streaming.
    """

    def __init__(self, max_queue_size: int = 1000):
        """
        Initialize the evaluation bus.

        Args:
            max_queue_size: Maximum number of pending tasks.
        """
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        self.results: Dict[str, List[EvaluationResult]] = {}
        self.evaluators: List[tuple] = []  # (name, callable)
        self._running = False
        self._workers: List[asyncio.Task] = []

    def register_evaluator(
        self,
        name: str,
        evaluator: Callable[[EvaluationTask], Coroutine[Any, Any, Dict]]
    ) -> None:
        """
        Register an evaluator function.

        Args:
            name: Name of the evaluator (e.g., "relevance", "hallucination").
            evaluator: Async function that processes EvaluationTask.
        """
        self.evaluators.append((name, evaluator))

    async def submit(self, task: EvaluationTask) -> str:
        """
        Submit a task for evaluation (non-blocking).

        Args:
            task: The evaluation task to process.

        Returns:
            Task ID for tracking results.
        """
        await self.queue.put(task)
        return task.task_id

    async def _process_task(self, task: EvaluationTask) -> None:
        """
        Process a single task through all evaluators in parallel.

        Args:
            task: The task to process.
        """
        import time

        async def run_evaluator(name: str, evaluator: Callable) -> EvaluationResult:
            """Run a single evaluator and wrap result."""
            start = time.perf_counter()
            try:
                result = await evaluator(task)
            except Exception as e:
                result = {"error": str(e)}
            processing_time = (time.perf_counter() - start) * 1000

            return EvaluationResult(
                task_id=task.task_id,
                chat_id=task.chat_id,
                turn_id=task.turn_id,
                evaluator_name=name,
                result=result,
                processing_time_ms=round(processing_time, 2)
            )

        # Fan-out: run all evaluators in parallel
        tasks = [
            run_evaluator(name, evaluator)
            for name, evaluator in self.evaluators
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Store results
        if task.task_id not in self.results:
            self.results[task.task_id] = []

        for result in results:
            if isinstance(result, EvaluationResult):
                self.results[task.task_id].append(result)

    async def _worker(self) -> None:
        """Worker coroutine that processes tasks from the queue."""
        while self._running:
            try:
                task = await asyncio.wait_for(
                    self.queue.get(),
                    timeout=1.0
                )
                await self._process_task(task)
                self.queue.task_done()
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break

    async def start(self, num_workers: int = 4) -> None:
        """
        Start the evaluation bus with worker pool.

        Args:
            num_workers: Number of concurrent workers.
        """
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker())
            for _ in range(num_workers)
        ]

    async def stop(self) -> None:
        """Stop the evaluation bus gracefully."""
        self._running = False

        # Wait for queue to drain
        await self.queue.join()

        # Cancel workers
        for worker in self._workers:
            worker.cancel()

        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []

    def get_results(self, task_id: str) -> Optional[List[EvaluationResult]]:
        """
        Get results for a completed task.

        Args:
            task_id: The task ID to retrieve.

        Returns:
            List of evaluation results, or None if not complete.
        """
        return self.results.get(task_id)

    async def wait_for_results(
        self,
        task_id: str,
        timeout: float = 30.0
    ) -> Optional[List[EvaluationResult]]:
        """
        Wait for results to be available.

        Args:
            task_id: The task ID to wait for.
            timeout: Maximum wait time in seconds.

        Returns:
            List of evaluation results, or None on timeout.
        """
        import time

        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            results = self.get_results(task_id)
            if results and len(results) == len(self.evaluators):
                return results
            await asyncio.sleep(0.1)

        return self.get_results(task_id)


def create_task_id(chat_id: int, turn_id: int) -> str:
    """
    Create a unique task ID.

    Args:
        chat_id: The chat ID.
        turn_id: The turn/message ID.

    Returns:
        Unique task identifier string.
    """
    timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    return f"{chat_id}_{turn_id}_{timestamp}"
