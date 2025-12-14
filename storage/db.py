"""
Storage Module for Metrics and Logs.

SQLite for structured metrics, JSONL for detailed logs.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import aiosqlite
    AIOSQLITE_AVAILABLE = True
except ImportError:
    AIOSQLITE_AVAILABLE = False


class MetricsStore:
    """
    SQLite-based metrics storage.

    Stores evaluation results in a structured format for
    querying and analysis.
    """

    def __init__(self, db_path: str = "storage/metrics.db"):
        """
        Initialize the metrics store.

        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = db_path
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """Ensure the storage directory exists."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    async def initialize(self) -> None:
        """Create tables if they don't exist."""
        if not AIOSQLITE_AVAILABLE:
            return

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER NOT NULL,
                    turn_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    relevance_score REAL,
                    context_coverage REAL,
                    hallucination_count INTEGER,
                    risk_score TEXT,
                    latency_ms REAL,
                    token_count INTEGER,
                    cost_estimate REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            await db.execute("""
                CREATE TABLE IF NOT EXISTS flagged_claims (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evaluation_id INTEGER NOT NULL,
                    claim TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL,
                    FOREIGN KEY (evaluation_id) REFERENCES evaluations (id)
                )
            """)

            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_evaluations_chat
                ON evaluations (chat_id)
            """)

            await db.commit()

    async def save_evaluation(
        self,
        chat_id: int,
        turn_id: int,
        evaluation: Dict[str, Any]
    ) -> int:
        """
        Save an evaluation result.

        Args:
            chat_id: The chat ID.
            turn_id: The turn/message ID.
            evaluation: The evaluation result dictionary.

        Returns:
            The inserted row ID.
        """
        if not AIOSQLITE_AVAILABLE:
            return -1

        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO evaluations (
                    chat_id, turn_id, timestamp,
                    relevance_score, context_coverage,
                    hallucination_count, risk_score,
                    latency_ms, token_count, cost_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    turn_id,
                    datetime.utcnow().isoformat(),
                    evaluation.get("relevance", {}).get(
                        "query_answer_similarity"
                    ),
                    evaluation.get("relevance", {}).get(
                        "answer_context_coverage"
                    ),
                    evaluation.get("hallucination", {}).get(
                        "hallucinated_claims", 0
                    ),
                    evaluation.get("hallucination", {}).get(
                        "risk_score", "unknown"
                    ),
                    evaluation.get("latency", {}).get("total_latency_ms"),
                    evaluation.get("latency", {}).get("output_tokens", 0),
                    evaluation.get("latency", {}).get("estimated_cost_usd", 0),
                )
            )

            evaluation_id = cursor.lastrowid

            # Save flagged claims
            flagged = evaluation.get("hallucination", {}).get(
                "flagged_claims", []
            )
            for claim in flagged:
                await db.execute(
                    """
                    INSERT INTO flagged_claims (
                        evaluation_id, claim, label, confidence
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        evaluation_id,
                        claim.get("claim", ""),
                        claim.get("label", ""),
                        claim.get("confidence", 0),
                    )
                )

            await db.commit()
            return evaluation_id

    async def get_evaluations(
        self,
        chat_id: Optional[int] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Retrieve evaluations from the database.

        Args:
            chat_id: Optional filter by chat ID.
            limit: Maximum number of results.

        Returns:
            List of evaluation dictionaries.
        """
        if not AIOSQLITE_AVAILABLE:
            return []

        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row

            if chat_id is not None:
                cursor = await db.execute(
                    """
                    SELECT * FROM evaluations
                    WHERE chat_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (chat_id, limit)
                )
            else:
                cursor = await db.execute(
                    """
                    SELECT * FROM evaluations
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,)
                )

            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


class JSONLLogger:
    """
    JSONL-based logging for detailed evaluation logs.

    Writes one JSON object per line for easy streaming and analysis.
    """

    def __init__(self, logs_dir: str = "storage/logs"):
        """
        Initialize the JSONL logger.

        Args:
            logs_dir: Directory for log files.
        """
        self.logs_dir = logs_dir
        self._ensure_directory()

    def _ensure_directory(self) -> None:
        """Ensure the logs directory exists."""
        Path(self.logs_dir).mkdir(parents=True, exist_ok=True)

    def _get_log_path(self) -> str:
        """Get the current log file path (daily rotation)."""
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
        return os.path.join(self.logs_dir, f"evaluations_{date_str}.jsonl")

    def log(self, data: Dict[str, Any]) -> None:
        """
        Log a record to the JSONL file.

        Args:
            data: Dictionary to log.
        """
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            **data
        }

        log_path = self._get_log_path()
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")

    def read_logs(
        self,
        date: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Read logs from a specific date.

        Args:
            date: Date string (YYYY-MM-DD), defaults to today.
            limit: Maximum number of entries to read.

        Returns:
            List of log entries.
        """
        if date is None:
            date = datetime.utcnow().strftime("%Y-%m-%d")

        log_path = os.path.join(self.logs_dir, f"evaluations_{date}.jsonl")

        if not os.path.exists(log_path):
            return []

        entries = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if len(entries) >= limit:
                    break
                try:
                    entries.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        return entries
