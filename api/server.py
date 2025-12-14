"""
FastAPI Server for LLM Evaluation Pipeline.

Async API gateway with streaming support.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.latency import LatencyMonitor, calculate_response_latency
from eval.embeddings import EmbeddingEvaluator, extract_context_texts
from eval.nli import NLIHallucinationDetector
from storage.db import MetricsStore, JSONLLogger


# Initialize FastAPI app
app = FastAPI(
    title="LLM Evaluation Pipeline",
    description="Real-time evaluation of AI responses",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize evaluators (lazy loading)
embedding_evaluator: Optional[EmbeddingEvaluator] = None
hallucination_detector: Optional[NLIHallucinationDetector] = None
latency_monitor: Optional[LatencyMonitor] = None
metrics_store: Optional[MetricsStore] = None
jsonl_logger: Optional[JSONLLogger] = None


def get_embedding_evaluator() -> EmbeddingEvaluator:
    """Get or create the embedding evaluator."""
    global embedding_evaluator
    if embedding_evaluator is None:
        embedding_evaluator = EmbeddingEvaluator()
    return embedding_evaluator


def get_hallucination_detector() -> NLIHallucinationDetector:
    """Get or create the hallucination detector."""
    global hallucination_detector
    if hallucination_detector is None:
        hallucination_detector = NLIHallucinationDetector()
    return hallucination_detector


def get_latency_monitor() -> LatencyMonitor:
    """Get or create the latency monitor."""
    global latency_monitor
    if latency_monitor is None:
        latency_monitor = LatencyMonitor()
    return latency_monitor


def get_metrics_store() -> MetricsStore:
    """Get or create the metrics store."""
    global metrics_store
    if metrics_store is None:
        metrics_store = MetricsStore()
    return metrics_store


def get_jsonl_logger() -> JSONLLogger:
    """Get or create the JSONL logger."""
    global jsonl_logger
    if jsonl_logger is None:
        jsonl_logger = JSONLLogger()
    return jsonl_logger


class EvaluationRequest(BaseModel):
    """Request model for evaluation endpoint."""

    chat_data: Dict[str, Any]
    context_data: Dict[str, Any]


class EvaluationResponse(BaseModel):
    """Response model for evaluation endpoint."""

    chat_id: int
    evaluation_timestamp: str
    turn_evaluations: List[Dict[str, Any]]
    overall_metrics: Dict[str, Any]


@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    store = get_metrics_store()
    await store.initialize()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_conversation(request: EvaluationRequest):
    """
    Evaluate an AI conversation against context.

    Analyzes all AI responses for:
    - Relevance to user queries
    - Completeness of answers
    - Hallucinations/factual accuracy
    - Response latency
    """
    chat_data = request.chat_data
    context_data = request.context_data

    chat_id = chat_data.get("chat_id", 0)
    turns = chat_data.get("conversation_turns", [])

    # Extract context texts
    context_texts = extract_context_texts(context_data)

    # Get evaluators
    emb_eval = get_embedding_evaluator()
    hall_detector = get_hallucination_detector()
    lat_monitor = get_latency_monitor()
    logger = get_jsonl_logger()

    turn_evaluations = []
    total_relevance = []
    total_hallucinations = 0
    total_latency = 0.0

    # Find user-AI pairs for evaluation
    for i, turn in enumerate(turns):
        if turn.get("role") != "AI/Chatbot":
            continue

        ai_response = turn.get("message", "")
        turn_id = turn.get("turn", i)
        response_time = turn.get("created_at", "")

        # Find preceding user message
        user_query = ""
        request_time = ""
        for j in range(i - 1, -1, -1):
            if turns[j].get("role") == "User":
                user_query = turns[j].get("message", "")
                request_time = turns[j].get("created_at", "")
                break

        if not user_query:
            continue

        # 1. Evaluate relevance
        relevance_metrics = emb_eval.evaluate_relevance(
            user_query=user_query,
            ai_response=ai_response,
            context_chunks=context_texts[:10]  # Limit for performance
        )

        # 2. Detect hallucinations
        hallucination_metrics = hall_detector.detect_hallucinations(
            ai_response=ai_response,
            context_chunks=context_texts[:10]
        )

        # 3. Calculate latency
        latency_ms = 0.0
        if request_time and response_time:
            try:
                latency_ms = calculate_response_latency(
                    request_time, response_time
                )
            except Exception:
                pass

        # 4. Token count
        token_count = lat_monitor.count_tokens(ai_response)

        # Compile turn evaluation
        turn_eval = {
            "turn": turn_id,
            "user_query": user_query[:200] + "..." if len(user_query) > 200 else user_query,
            "ai_response": ai_response[:200] + "..." if len(ai_response) > 200 else ai_response,
            "relevance": emb_eval.to_dict(relevance_metrics),
            "hallucination": hall_detector.to_dict(hallucination_metrics),
            "latency_ms": round(latency_ms, 2),
            "token_count": token_count,
        }

        turn_evaluations.append(turn_eval)

        # Aggregate metrics
        total_relevance.append(relevance_metrics.query_answer_similarity)
        total_hallucinations += hallucination_metrics.hallucinated_claims
        total_latency += latency_ms

        # Log to JSONL
        logger.log({
            "chat_id": chat_id,
            "turn_id": turn_id,
            "evaluation": turn_eval
        })

    # Calculate overall metrics
    avg_relevance = (
        sum(total_relevance) / len(total_relevance)
        if total_relevance else 0.0
    )
    avg_latency = (
        total_latency / len(turn_evaluations)
        if turn_evaluations else 0.0
    )

    overall_metrics = {
        "avg_relevance_score": round(avg_relevance, 4),
        "total_hallucinated_claims": total_hallucinations,
        "avg_latency_ms": round(avg_latency, 2),
        "turns_evaluated": len(turn_evaluations),
        "risk_level": (
            "high" if total_hallucinations > 2
            else "medium" if total_hallucinations > 0
            else "low"
        ),
    }

    return EvaluationResponse(
        chat_id=chat_id,
        evaluation_timestamp=datetime.utcnow().isoformat(),
        turn_evaluations=turn_evaluations,
        overall_metrics=overall_metrics
    )


@app.post("/evaluate/files")
async def evaluate_from_files(
    chat: UploadFile = File(...),
    context: UploadFile = File(...)
):
    """
    Evaluate from uploaded JSON files.

    Accepts two file uploads:
    - chat: Chat conversation JSON
    - context: Context vectors JSON
    """
    try:
        chat_content = await chat.read()
        chat_data = json.loads(chat_content)

        context_content = await context.read()
        context_data = json.loads(context_content)

        request = EvaluationRequest(
            chat_data=chat_data,
            context_data=context_data
        )

        return await evaluate_conversation(request)

    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {str(e)}"
        )


@app.get("/metrics")
async def get_metrics(chat_id: Optional[int] = None, limit: int = 100):
    """
    Retrieve stored evaluation metrics.

    Args:
        chat_id: Optional filter by chat ID.
        limit: Maximum number of results.
    """
    store = get_metrics_store()
    evaluations = await store.get_evaluations(chat_id=chat_id, limit=limit)
    return {"evaluations": evaluations, "count": len(evaluations)}


# Run with: python -m api.server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
