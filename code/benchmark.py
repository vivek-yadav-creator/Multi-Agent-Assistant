"""
Resumable benchmark runner.

Examples:
    python benchmark.py                 # evaluate next 5 unfinished queries
    python benchmark.py --batch-size 10 # evaluate next 10
    python benchmark.py --batch-size 100
    python benchmark.py --reset         # start a fresh checkpoint
"""

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone

from backend import planner_node, run_research_query, CONFIG
from baseline import run_baseline_query
from querys import TEST_QUERIES

CHECKPOINT_FILE = "benchmark_checkpoint_2.json"
SUMMARY_FILE = "benchmark_summary_2.json"

def load_checkpoint():
    if not os.path.exists(CHECKPOINT_FILE):
        return {"version": 1, "results": []}

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Checkpoint file has an invalid format.")
    return data

def save_json_atomic(path, data):
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        prefix="benchmark_", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def calculate_summary(results):
    count = len(results)

    routed_cost = sum(row["routed"]["total_cost_usd"] for row in results)
    baseline_cost = sum(row["baseline"]["total_cost_usd"] for row in results)
    routed_latency = sum(row["routed"]["total_latency_sec"] for row in results)
    baseline_latency = sum(row["baseline"]["total_latency_sec"] for row in results)

    routed_tokens_in = 0
    routed_tokens_out = 0
    baseline_tokens_in = 0
    baseline_tokens_out = 0
    cheap_count = 0
    strong_count = 0
    fallback_calls = 0
    truncated_count = 0

    for row in results:
        for item in row["routed"]["results"]:
            cheap_count += item["tier"] == "cheap"
            strong_count += item["tier"] == "strong"
            fallback_calls += item["provider"] == "openrouter"
            truncated_count += item["truncated"]
            routed_tokens_in += item["tokens_in"]
            routed_tokens_out += item["tokens_out"]

        for item in row["baseline"]["results"]:
            baseline_tokens_in += item["tokens_in"]
            baseline_tokens_out += item["tokens_out"]

        for key in ("planner_metrics", "writer_metrics"):
            metrics = row["routed"].get(key, {})
            routed_tokens_in += metrics.get("tokens_in", 0)
            routed_tokens_out += metrics.get("tokens_out", 0)

            metrics = row["baseline"].get(key, {})
            baseline_tokens_in += metrics.get("tokens_in", 0)
            baseline_tokens_out += metrics.get("tokens_out", 0)

    cost_savings = (
        (1 - routed_cost / baseline_cost) * 100 if baseline_cost else 0
    )
    latency_savings = (
        (1 - routed_latency / baseline_latency) * 100
        if baseline_latency else 0
    )

    return {
        "completed_queries": count,
        "dataset_queries": len(TEST_QUERIES),
        "remaining_queries": len(TEST_QUERIES) - count,
        "routed_total_cost_usd": round(routed_cost, 8),
        "baseline_total_cost_usd": round(baseline_cost, 8),
        "cost_savings_percent": round(cost_savings, 2),
        "routed_total_latency_sec": round(routed_latency, 3),
        "baseline_total_latency_sec": round(baseline_latency, 3),
        "latency_savings_percent": round(latency_savings, 2),
        "routed_average_cost_per_query_usd": round(routed_cost / count, 8) if count else 0,
        "baseline_average_cost_per_query_usd": round(baseline_cost / count, 8) if count else 0,
        "routed_average_latency_sec": round(routed_latency / count, 3) if count else 0,
        "baseline_average_latency_sec": round(baseline_latency / count, 3) if count else 0,
        "routed_tokens_in": routed_tokens_in,
        "routed_tokens_out": routed_tokens_out,
        "baseline_tokens_in": baseline_tokens_in,
        "baseline_tokens_out": baseline_tokens_out,
        "cheap_subquestions": cheap_count,
        "strong_subquestions": strong_count,
        "openrouter_fallback_research_calls": fallback_calls,
        "truncated_routed_research_answers": truncated_count,
    }

def main():
    parser = argparse.ArgumentParser(description="Resumable 100-query benchmark")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print("Old checkpoint removed.")

    checkpoint = load_checkpoint()
    completed_ids = {row["query_id"] for row in checkpoint["results"]}

    pending = [
        (index, query)
        for index, query in enumerate(TEST_QUERIES, start=1)
        if index not in completed_ids
    ]

    if not pending:
        print("All dataset queries are already completed.")
        summary = calculate_summary(checkpoint["results"])
        save_json_atomic(SUMMARY_FILE, summary)
        print_summary(summary)
        return

    batch = pending[:args.batch_size]
    print(
        f"\nStarting {len(batch)} new queries. "
        f"Already completed: {len(completed_ids)}/{len(TEST_QUERIES)}\n"
    )

    for index, query in batch:
        print(f"[{index}/{len(TEST_QUERIES)}] {query[:85]}...")

        # Run planner once. Both systems receive identical sub-questions.
        planned = planner_node({
            "original_query": query,
            "sub_questions": [],
            "results": [],
            "final_answer": "",
            "final_answer_truncated": False,
            "total_cost_usd": 0.0,
            "total_latency_sec": 0.0,
        })

        sub_questions = planned["sub_questions"]
        planner_metrics = planned["planner_metrics"]

        routed = run_research_query(
            query, sub_questions=sub_questions, planner_metrics=planner_metrics
        )
        baseline = run_baseline_query(
            query, sub_questions=sub_questions, planner_metrics=planner_metrics
        )

        row = {
            "query_id": index,
            "query": query,
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "sub_questions": sub_questions,
            "routed": routed,
            "baseline": baseline,
        }

        checkpoint["results"].append(row)
        checkpoint["results"].sort(key=lambda item: item["query_id"])
        checkpoint["updated_at_utc"] = datetime.now(timezone.utc).isoformat()

        # Save after EVERY completed query, not just after the batch.
        save_json_atomic(CHECKPOINT_FILE, checkpoint)

        print(
            f"   Routed ${routed['total_cost_usd']:.8f} | "
            f"{routed['total_latency_sec']:.2f}s"
        )
        print(
            f"   Baseline ${baseline['total_cost_usd']:.8f} | "
            f"{baseline['total_latency_sec']:.2f}s"
        )
        print("   Checkpoint saved.\n")

    summary = calculate_summary(checkpoint["results"])
    save_json_atomic(SUMMARY_FILE, summary)
    print_summary(summary)

def print_summary(summary):
    print("\n" + "=" * 58)
    print("OVERALL BENCHMARK SUMMARY (ALL COMPLETED QUERIES)")
    print("=" * 58)
    print(
        f"Completed: {summary['completed_queries']}/"
        f"{summary['dataset_queries']} | "
        f"Remaining: {summary['remaining_queries']}"
    )
    print(f"Routed total cost:   ${summary['routed_total_cost_usd']:.8f}")
    print(f"Baseline total cost: ${summary['baseline_total_cost_usd']:.8f}")
    print(f"Cost savings:        {summary['cost_savings_percent']:.2f}%")
    print()
    print(f"Routed latency:      {summary['routed_total_latency_sec']:.2f}s")
    print(f"Baseline latency:    {summary['baseline_total_latency_sec']:.2f}s")
    print(f"Latency savings:     {summary['latency_savings_percent']:.2f}%")
    print()
    print(f"Cheap sub-questions: {summary['cheap_subquestions']}")
    print(f"Strong sub-questions:{summary['strong_subquestions']}")
    print(f"OpenRouter fallback research calls: {summary['openrouter_fallback_research_calls']}")
    print(f"Routed truncated research answers: {summary['truncated_routed_research_answers']}")
    print("=" * 58)
    print(f"Saved: {CHECKPOINT_FILE} and {SUMMARY_FILE}")

if __name__ == "__main__":
    main()
