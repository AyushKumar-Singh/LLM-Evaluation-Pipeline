#!/usr/bin/env python3
"""
LLM Evaluation Pipeline - CLI Entry Point.

Evaluate AI responses for relevance, completeness, and hallucinations.
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from eval.latency import LatencyMonitor, calculate_response_latency
from eval.embeddings import EmbeddingEvaluator, extract_context_texts
from eval.nli import NLIHallucinationDetector
from storage.db import JSONLLogger


def load_json_file(file_path: str) -> Dict[str, Any]:
    """
    Load and parse a JSON file.

    Args:
        file_path: Path to JSON file.

    Returns:
        Parsed JSON data.

    Raises:
        FileNotFoundError: If file doesn't exist.
        json.JSONDecodeError: If JSON is invalid.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_conversation(
    chat_data: Dict[str, Any],
    context_data: Dict[str, Any],
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Evaluate an AI conversation against context.

    Args:
        chat_data: Parsed chat conversation JSON.
        context_data: Parsed context vectors JSON.
        verbose: Whether to print progress.

    Returns:
        Complete evaluation report.
    """
    chat_id = chat_data.get("chat_id", 0)
    turns = chat_data.get("conversation_turns", [])

    # Extract context texts from vector data
    context_texts = extract_context_texts(context_data)

    if verbose:
        print(f"[INFO] Chat ID: {chat_id}")
        print(f"[INFO] Total turns: {len(turns)}")
        print(f"[INFO] Context chunks: {len(context_texts)}")

    # Initialize evaluators
    if verbose:
        print("[INFO] Loading embedding model...")
    emb_eval = EmbeddingEvaluator()

    if verbose:
        print("[INFO] Loading NLI model...")
    hall_detector = NLIHallucinationDetector()

    lat_monitor = LatencyMonitor()
    logger = JSONLLogger()

    turn_evaluations = []
    total_relevance = []
    total_hallucinations = 0
    total_latency = 0.0

    # Find user-AI pairs for evaluation
    ai_turns = [
        (i, turn) for i, turn in enumerate(turns)
        if turn.get("role") == "AI/Chatbot"
    ]

    if verbose:
        print(f"[INFO] Evaluating {len(ai_turns)} AI responses...")

    for idx, (i, turn) in enumerate(ai_turns):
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

        if verbose:
            print(f"  [{idx + 1}/{len(ai_turns)}] Turn {turn_id}...")

        # 1. Evaluate relevance
        relevance_metrics = emb_eval.evaluate_relevance(
            user_query=user_query,
            ai_response=ai_response,
            context_chunks=context_texts[:10]
        )

        # 2. Detect hallucinations
        hallucination_metrics = hall_detector.detect_hallucinations(
            ai_response=ai_response,
            context_chunks=context_texts[:10]
        )

        # 3. Calculate latency from timestamps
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
            "user_query": user_query,
            "ai_response": ai_response,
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
            "evaluation": {
                "relevance": emb_eval.to_dict(relevance_metrics),
                "hallucination": hall_detector.to_dict(hallucination_metrics),
            }
        })

        # Print hallucination warnings
        if hallucination_metrics.hallucinated_claims > 0:
            print(f"  [WARNING] Turn {turn_id}: "
                  f"{hallucination_metrics.hallucinated_claims} "
                  f"potential hallucination(s) detected")
            for claim in hallucination_metrics.flagged_claims:
                print(f"    - {claim.claim[:80]}...")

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

    return {
        "chat_id": chat_id,
        "evaluation_timestamp": datetime.utcnow().isoformat(),
        "overall_metrics": overall_metrics,
        "turn_evaluations": turn_evaluations,
    }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate AI responses for accuracy and relevance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --chat input-data/sample-chat-conversation-01.json \\
                     --context input-data/sample_context_vectors-01.json

  python evaluate.py --chat chat.json --context context.json --output report.json
        """
    )

    parser.add_argument(
        "--chat",
        required=True,
        help="Path to chat conversation JSON file"
    )
    parser.add_argument(
        "--context",
        required=True,
        help="Path to context vectors JSON file"
    )
    parser.add_argument(
        "--output",
        help="Path to output JSON file (default: stdout)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Print progress information"
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output"
    )

    args = parser.parse_args()

    # Load input files
    try:
        if args.verbose:
            print(f"[INFO] Loading chat: {args.chat}")
        chat_data = load_json_file(args.chat)
    except FileNotFoundError:
        print(f"[ERROR] Chat file not found: {args.chat}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON in chat file: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        if args.verbose:
            print(f"[INFO] Loading context: {args.context}")
        context_data = load_json_file(args.context)
    except FileNotFoundError:
        print(f"[ERROR] Context file not found: {args.context}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"[ERROR] Invalid JSON in context file: {e}", file=sys.stderr)
        sys.exit(1)

    # Run evaluation
    if args.verbose:
        print("[INFO] Starting evaluation...")
        print("-" * 50)

    try:
        result = evaluate_conversation(
            chat_data=chat_data,
            context_data=context_data,
            verbose=args.verbose
        )
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}", file=sys.stderr)
        sys.exit(1)

    # Output results
    if args.verbose:
        print("-" * 50)
        print("[INFO] Evaluation complete!")
        print(f"[INFO] Turns evaluated: {result['overall_metrics']['turns_evaluated']}")
        print(f"[INFO] Avg relevance: {result['overall_metrics']['avg_relevance_score']:.2f}")
        print(f"[INFO] Hallucinations: {result['overall_metrics']['total_hallucinated_claims']}")
        print(f"[INFO] Risk level: {result['overall_metrics']['risk_level']}")

    indent = 2 if args.pretty else None
    output_json = json.dumps(result, indent=indent, ensure_ascii=False)

    if args.output:
        # Ensure output directory exists
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(args.output, "w", encoding="utf-8") as f:
            f.write(output_json)

        if args.verbose:
            print(f"[INFO] Results saved to: {args.output}")
    else:
        print(output_json)


if __name__ == "__main__":
    main()
