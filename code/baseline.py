"""Always-strong baseline using the exact same planner questions as routed mode."""

from backend import (
    CONFIG,
    ResearchState,
    _call_model,
    writer_node,
)

def baseline_research_node(state: ResearchState) -> ResearchState:
    results = []

    for sub_q in state["sub_questions"]:
        prompt = (
            f"{sub_q}\n\n"
            "Answer in 3-5 sentences of plain prose. "
            "Do not use markdown tables, headers, or bullet lists. "
            "This is one sub-answer that will be merged with others later."
        )

        call = _call_model(
            CONFIG["strong_model"],
            "strong",
            prompt,
            CONFIG["max_tokens_strong"],
        )

        results.append({
            "question": sub_q,
            "tier": "strong",
            "answer": call["response"].content,
            "tokens_in": call["tokens_in"],
            "tokens_out": call["tokens_out"],
            "cost_usd": call["cost_usd"],
            "latency_sec": call["latency_sec"],
            "truncated": call["truncated"],
            "provider": call["provider"],
        })

    return {**state, "results": results}

def run_baseline_query(
    query: str,
    sub_questions: list,
    planner_metrics: dict,
) -> dict:
    state: ResearchState = {
        "original_query": query,
        "sub_questions": sub_questions,
        "results": [],
        "final_answer": "",
        "final_answer_truncated": False,
        "total_cost_usd": 0.0,
        "total_latency_sec": 0.0,
        "planner_metrics": planner_metrics,
    }

    state = baseline_research_node(state)
    return writer_node(state)
