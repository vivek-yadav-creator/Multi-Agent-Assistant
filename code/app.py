
import streamlit as st
import time

from backend import run_research_query


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🤖",
    layout="wide"
)


# --------------------------------------------------
# STREAMING HELPER
# --------------------------------------------------

def stream_text(text):
    """Display completed text gradually in a streaming style."""
    words = text.split(" ")

    for word in words:
        yield word + " "
        time.sleep(0.025)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🤖 Multi-Agent Research Assistant")

st.markdown(
    """
    Ask a research question and let the system break it into smaller tasks,
    intelligently route them to different LLM tiers, and synthesize the findings.

    **Powered by LangGraph, LiteLLM, and Groq with OpenRouter fallback.**
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ About the System")

    st.markdown(
        """
        **Research Workflow**

        1. Planner breaks down your question.
        2. Complexity classifier evaluates each sub-question.
        3. Cheap or strong model is selected.
        4. Research tasks run in parallel.
        5. Writer combines the findings.
        """
    )

    st.divider()

    st.subheader("🧠 Model Routing")

    st.markdown(
        """
        **Cheap Tier**

        `GPT-OSS 20B`

        **Strong Tier**

        `GPT-OSS 120B`

        **Fallback Provider**

        OpenRouter
        """
    )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# DISPLAY PREVIOUS CONVERSATION
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and "metrics" in message:

            metrics = message["metrics"]

            st.divider()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Cost",
                f"${metrics['cost']:.8f}"
            )

            col2.metric(
                "Summed Model Latency",
                f"{metrics['latency']:.2f}s"
            )

            col3.metric(
                "Research Tasks",
                metrics["tasks"]
            )


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

query = st.chat_input("Ask your research question...")


if query:

    # Display user message
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    with st.chat_message("user"):
        st.markdown(query)

    # --------------------------------------------------
    # RUN RESEARCH PIPELINE
    # --------------------------------------------------

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "🧠 Planning, routing and researching your question..."
            ):

                start_time = time.perf_counter()

                result = run_research_query(query)

                end_time = time.perf_counter()

                answer = result["final_answer"]

            if not answer:
                answer = "The research pipeline did not generate an answer."

            # --------------------------------------------------
            # FINAL ANSWER WITH STREAMING DISPLAY
            # --------------------------------------------------

            st.subheader("📝 Research Answer")

            st.write_stream(stream_text(answer))

            # --------------------------------------------------
            # RESEARCH METRICS
            # --------------------------------------------------

            research_results = result.get("results", [])

            cheap_count = sum(
                item["tier"] == "cheap"
                for item in research_results
            )

            strong_count = sum(
                item["tier"] == "strong"
                for item in research_results
            )

            fallback_count = sum(
                item["provider"] == "openrouter"
                for item in research_results
            )

            total_tokens_in = (
                result.get("planner_metrics", {}).get("tokens_in", 0)
                + result.get("writer_metrics", {}).get("tokens_in", 0)
                + sum(item["tokens_in"] for item in research_results)
            )

            total_tokens_out = (
                result.get("planner_metrics", {}).get("tokens_out", 0)
                + result.get("writer_metrics", {}).get("tokens_out", 0)
                + sum(item["tokens_out"] for item in research_results)
            )

            metrics = {
                "cost": result["total_cost_usd"],
                "latency": result["total_latency_sec"],
                "tasks": len(research_results)
            }

            # --------------------------------------------------
            # METRICS DISPLAY
            # --------------------------------------------------

            st.divider()

            st.subheader("📊 Execution Metrics")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Estimated Cost",
                f"${result['total_cost_usd']:.8f}"
            )

            col2.metric(
                "Summed Model Latency",
                f"{result['total_latency_sec']:.2f}s"
            )

            col3.metric(
                "Total Research Tasks",
                len(research_results)
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Cheap Tasks", cheap_count)
            col2.metric("Strong Tasks", strong_count)
            col3.metric("OpenRouter Fallbacks", fallback_count)

            col1, col2 = st.columns(2)

            col1.metric("Input Tokens", total_tokens_in)
            col2.metric("Output Tokens", total_tokens_out)

            st.caption(
                f"Wall-clock execution time: "
                f"{end_time - start_time:.2f} seconds"
            )

            # --------------------------------------------------
            # PLANNER OUTPUT
            # --------------------------------------------------

            with st.expander("🔍 View Planner Sub-Questions"):

                for index, question in enumerate(
                    result.get("sub_questions", []),
                    start=1
                ):

                    st.markdown(f"**{index}. {question}**")

            # --------------------------------------------------
            # RESEARCH DETAILS
            # --------------------------------------------------

            with st.expander("⚙️ View Model Routing Details"):

                for index, item in enumerate(
                    research_results,
                    start=1
                ):

                    st.markdown(f"### Research Task {index}")

                    st.write(item["question"])

                    col1, col2, col3 = st.columns(3)

                    col1.write(
                        f"**Model Tier:** {item['tier'].upper()}"
                    )

                    col2.write(
                        f"**Provider:** {item['provider']}"
                    )

                    col3.write(
                        f"**Latency:** {item['latency_sec']}s"
                    )

                    st.write(
                        f"**Cost:** ${item['cost_usd']:.8f}"
                    )

                    st.write(
                        f"**Tokens:** {item['tokens_in']} in / "
                        f"{item['tokens_out']} out"
                    )

                    st.write("**Research Answer:**")
                    st.write(item["answer"])

                    if item["truncated"]:
                        st.warning("This research answer was truncated.")

                    st.divider()

            # --------------------------------------------------
            # SAVE ASSISTANT RESPONSE
            # --------------------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "metrics": metrics
            })

        except Exception as e:

            st.error(f"Something went wrong: {str(e)}")
