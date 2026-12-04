
"""
Multi-agent research assistant with cost-aware model routing and provider fallback.

Flow:
planner -> research (cheap/strong routing) -> writer

LiteLLM sends requests to Groq first and falls back to OpenRouter.
"""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
import time
from types import SimpleNamespace
from typing import TypedDict, List, Optional

from dotenv import load_dotenv
from litellm import Router
from langgraph.graph import StateGraph, END

load_dotenv()

CONFIG = {
    "cheap_model": "cheap",
    "strong_model": "strong",
    "max_sub_questions": 4,
    "max_tokens_cheap": 512,
    "max_tokens_strong": 2048,

    # USD per 1M tokens
    "pricing": {
        "groq": {
            "cheap": {"input": 0.075, "output": 0.30},
            "strong": {"input": 0.15, "output": 0.60},
        },
        "openrouter": {
            "cheap": {"input": 0.07, "output": 0.20},
            "strong": {"input": 0.60, "output": 2.40},
        },
    },
}

# Groq is primary. OpenRouter is the fallback.

model_router = Router(
    model_list=[
        # ---------------- CHEAP / WEAK ----------------
        {
            "model_name": "cheap",
            "litellm_params": {
                "model": "groq/openai/gpt-oss-20b",
                "api_key": os.getenv("GROQ_API_KEY"),
            },
        },
        {
            "model_name": "cheap_openrouter",
            "litellm_params": {
                "model": "openrouter/nvidia/nemotron-3.5-lightning:free",
                "api_key": os.getenv("OPENROUTER_API_KEY"),
            },
        },

        # ---------------- STRONG ----------------
        {
            "model_name": "strong",
            "litellm_params": {
                "model": "groq/openai/gpt-oss-120b",
                "api_key": os.getenv("GROQ_API_KEY"),
            },
        },
        {
            "model_name": "strong_openrouter",
            "litellm_params": {
                "model": "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
                "api_key": os.getenv("OPENROUTER_API_KEY"),
            },
        },
    ],

    fallbacks=[
        {"cheap": ["cheap_openrouter"]},
        {"strong": ["strong_openrouter"]},
    ],

    num_retries=1,
    timeout=120,
)


class SubQuestionResult(TypedDict):
    question: str
    tier: str
    answer: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_sec: float
    truncated: bool
    provider: str


class ResearchState(TypedDict, total=False):
    original_query: str
    sub_questions: List[str]
    results: List[SubQuestionResult]
    final_answer: str
    final_answer_truncated: bool
    total_cost_usd: float
    total_latency_sec: float
    planner_metrics: dict
    writer_metrics: dict


def _provider_from_response(response) -> str:
    """Read LiteLLM provider metadata when available."""
    hidden = getattr(response, "_hidden_params", {}) or {}
    provider = hidden.get("custom_llm_provider") or hidden.get("provider")

    if provider:
        provider = str(provider).lower()
        if "openrouter" in provider:
            return "openrouter"
        if "groq" in provider:
            return "groq"

    model_name = str(getattr(response, "model", "") or "").lower()

    if "openrouter" in model_name:
        return "openrouter"

    return "groq"  # Groq is primary; used only if provider metadata is absent.


def _invoke_with_retry(model_name: str, prompt: str, max_tokens: int):
    """LiteLLM Router retries and switches to OpenRouter on provider failure."""
    response = model_router.completion(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
    )

    message = response.choices[0].message
    usage = getattr(response, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", 0) if usage else 0
    tokens_out = getattr(usage, "completion_tokens", 0) if usage else 0

    finish_reason = response.choices[0].finish_reason
    provider = _provider_from_response(response)

    return SimpleNamespace(
        content=message.content or "",
        usage_metadata={
            "input_tokens": tokens_in or 0,
            "output_tokens": tokens_out or 0,
        },
        response_metadata={"finish_reason": finish_reason},
        provider=provider,
    )


def _extract_usage(response) -> tuple:
    usage = getattr(response, "usage_metadata", None) or {}
    return usage.get("input_tokens", 0), usage.get("output_tokens", 0)


def _was_truncated(response) -> bool:
    return (response.response_metadata or {}).get("finish_reason") == "length"


def _estimate_cost(tier: str, provider: str, tokens_in: int, tokens_out: int) -> float:
    rates = CONFIG["pricing"].get(provider, CONFIG["pricing"]["groq"])[tier]
    return (
        (tokens_in / 1_000_000) * rates["input"]
        + (tokens_out / 1_000_000) * rates["output"]
    )


def _call_model(model_name, tier, prompt, max_tokens):
    start = time.perf_counter()

    response = _invoke_with_retry(
        model_name, prompt, max_tokens
    )

    elapsed = time.perf_counter() - start

    tokens_in, tokens_out = _extract_usage(response)
    provider = response.provider

    actual_model = getattr(
        response, "model", model_name
    )

    return {
        "response": response,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "provider": provider,
        "model_used": actual_model,
        "cost_usd": round(
            _estimate_cost(
                tier, provider, tokens_in, tokens_out
            ), 8
        ),
        "latency_sec": round(elapsed, 3),
        "truncated": _was_truncated(response),
    }


_REASONING_KEYWORDS = (
    "why",
    "how does",
    "how can",
    "analyze",
    "compare",
    "evaluate",
    "justify",
    "trade-off",
    "tradeoff",
    "pros and cons",
    "advantages and disadvantages",
    "implications",
    "relationship between",
    "explain why",
    "critically assess",
)

def classify_complexity(sub_question: str) -> str:
    q = sub_question.lower().strip()
    words = q.split()

    # Explicit reasoning and analytical tasks
    if any(keyword in q for keyword in _REASONING_KEYWORDS):
        return "strong"

    # Long questions often require additional reasoning
    if len(words) > 22:
        return "strong"

    # Multiple independent factual questions can remain cheap
    if len(re.findall(r"\b(?:and|or)\b", q)) >= 2:
        return "strong"

    return "cheap"


def planner_node(state: ResearchState) -> ResearchState:
    prompt = (
        f"Break the question into the minimum number of {CONFIG['max_sub_questions']} or fewer"
        "independent sub-questions needed to answer it fully. "
        "Use no more than 3 sub-questions. "
        "Do not split simple factual questions unnecessarily. "
        "Return ONLY a JSON array of strings, nothing else.\n\n"
        f"Question: {state['original_query']}"
    )

    call = _call_model(
        CONFIG["strong_model"], "strong", prompt, CONFIG["max_tokens_strong"]
    )

    try:
        sub_questions = json.loads(call["response"].content.strip())
        if not isinstance(sub_questions, list) or not sub_questions:
            raise ValueError("Planner returned an empty or invalid list.")
        sub_questions = [str(q).strip() for q in sub_questions if str(q).strip()]
    except (json.JSONDecodeError, ValueError):
        sub_questions = [state["original_query"]]

    sub_questions = sub_questions[:CONFIG["max_sub_questions"]]
    planner_metrics = {
        "tokens_in": call["tokens_in"],
        "tokens_out": call["tokens_out"],
        "cost_usd": call["cost_usd"],
        "latency_sec": call["latency_sec"],
        "provider": call["provider"],
        "truncated": call["truncated"],
    }

    return {
        **state,
        "sub_questions": sub_questions,
        "planner_metrics": planner_metrics,
    }


def research_node(state: ResearchState) -> ResearchState:

    def process_question(sub_q):

        tier = classify_complexity(sub_q)

        model_name = (
            CONFIG["cheap_model"]
            if tier == "cheap"
            else CONFIG["strong_model"]
        )

        max_tokens = (
            CONFIG["max_tokens_cheap"]
            if tier == "cheap"
            else CONFIG["max_tokens_strong"]
        )

        prompt = (
            f"{sub_q}\n\n"
            "Answer in 3-5 sentences of plain prose. "
            "Be accurate, concise and directly answer the question. "
            "Avoid unnecessary background information."
        )

        call = _call_model(
            model_name, tier, prompt, max_tokens
        )

        return {
            "question": sub_q,
            "tier": tier,
            "answer": call["response"].content,
            "tokens_in": call["tokens_in"],
            "tokens_out": call["tokens_out"],
            "cost_usd": call["cost_usd"],
            "latency_sec": call["latency_sec"],
            "truncated": call["truncated"],
            "provider": call["provider"],
        }

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                process_question,
                state["sub_questions"]
            )
        )

    return {
        **state,
        "results": results
    }


def writer_node(state: ResearchState) -> ResearchState:
    context = "\n\n".join(
        f"Sub-question: {result['question']}\n"
        f"Answer: {result['answer'][:600]}"
        for result in state["results"]
    )

    prompt = (
        f"Original question: {state['original_query']}\n\n"
        f"Research findings:\n{context}\n\n"
        "Synthesize these findings into one clear answer of no more than 300 words. "
        "Use short paragraphs, not tables. Integrate the findings rather than listing them."
    )

    call = _call_model(
        CONFIG["strong_model"], "strong", prompt, CONFIG["max_tokens_strong"]
    )

    planner_metrics = state.get("planner_metrics", {})
    research_cost = sum(item["cost_usd"] for item in state["results"])
    research_latency = sum(item["latency_sec"] for item in state["results"])

    total_cost = (
        planner_metrics.get("cost_usd", 0)
        + research_cost
        + call["cost_usd"]
    )
    total_latency = (
        planner_metrics.get("latency_sec", 0)
        + research_latency
        + call["latency_sec"]
    )

    writer_metrics = {
        "tokens_in": call["tokens_in"],
        "tokens_out": call["tokens_out"],
        "cost_usd": call["cost_usd"],
        "latency_sec": call["latency_sec"],
        "provider": call["provider"],
        "truncated": call["truncated"],
    }

    return {
        **state,
        "final_answer": call["response"].content,
        "final_answer_truncated": call["truncated"],
        "writer_metrics": writer_metrics,
        "total_cost_usd": round(total_cost, 8),
        "total_latency_sec": round(total_latency, 3),
    }


def build_graph():
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("research", research_node)
    graph.add_node("writer", writer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "research")
    graph.add_edge("research", "writer")
    graph.add_edge("writer", END)

    return graph.compile()


def run_research_query(
    query: str,
    sub_questions: Optional[List[str]] = None,
    planner_metrics: Optional[dict] = None,
) -> ResearchState:
    """Run routed pipeline. Pass shared planner output for fair baseline comparison."""
    state: ResearchState = {
        "original_query": query,
        "sub_questions": sub_questions or [],
        "results": [],
        "final_answer": "",
        "final_answer_truncated": False,
        "total_cost_usd": 0.0,
        "total_latency_sec": 0.0,
        "planner_metrics": planner_metrics or {},
    }

    if sub_questions is None:
        return build_graph().invoke(state)

    graph = StateGraph(ResearchState)
    graph.add_node("research", research_node)
    graph.add_node("writer", writer_node)
    graph.set_entry_point("research")
    graph.add_edge("research", "writer")
    graph.add_edge("writer", END)
    return graph.compile().invoke(state)


if __name__ == "__main__":
    result = run_research_query(
        "What year was Python created, who created NumPy, and how does gradient descent work?"
    )
    print("Sub-questions:", result["sub_questions"])
    for item in result["results"]:
        print(
            f"\n[{item['tier'].upper()}] {item['question']}\n"
            f"Provider: {item['provider']} | "
            f"Tokens: {item['tokens_in']} in / {item['tokens_out']} out | "
            f"Cost: ${item['cost_usd']:.8f} | "
            f"Latency: {item['latency_sec']}s"
        )
    print("\nFINAL ANSWER\n", result["final_answer"])
    print(
        f"\nTotal cost: ${result['total_cost_usd']:.8f} | "
        f"Total latency: {result['total_latency_sec']}s"
    )
