# 🚀 Multi-Agent Research Assistant | Cost-Aware LLM Routing & Benchmarking

A cost-aware, multi-agent research assistant built with **Python, LangGraph, and LiteLLM**. The system decomposes complex user queries into smaller sub-questions, dynamically routes each research task to a cheap or strong LLM based on a deterministic complexity heuristic, and combines the findings into a single coherent answer.

Unlike a basic multi-agent workflow, this project focuses on measuring whether intelligent model routing can reduce LLM costs and cumulative model-call latency without sending every research task to the most powerful model.

It also includes an **always-strong-model baseline** and a resumable 100-query benchmark to compare both approaches under the same planner-generated sub-questions.

---

## 💡 Project Motivation

LLM applications often use powerful models for every task, even when a question only requires a straightforward factual answer.

This can increase API costs and introduce unnecessary processing time.

The goal of this project was to explore a more cost-aware approach:

- Use a cheaper model for straightforward factual questions.
- Reserve a stronger model for complex reasoning and analytical questions.
- Use a strong model for query planning and final answer synthesis.
- Track token usage, estimated API costs, and model-call latency.
- Compare the routed approach against an always-strong-model baseline.

The main objective was to measure the impact of model routing using a repeatable benchmark rather than relying on a few manually selected examples.

---

## ⚙️ Architecture

The application follows a three-stage LangGraph workflow.

```text
                 User Query
                     |
                     ▼
              ┌────────────┐
              │  PLANNER   │
              │ Strong LLM │
              └────────────┘
                     |
                     ▼
           Generate Sub-Questions
                     |
                     ▼
              ┌────────────┐
              │  RESEARCH  │
              │            │
              │ Complexity │
              │ Classifier │
              └────────────┘
                     |
             ┌───────┴────────┐
             ▼                ▼
       ┌──────────┐     ┌──────────┐
       │  CHEAP   │     │  STRONG  │
       │  MODEL   │     │  MODEL   │
       │ GPT-OSS  │     │ GPT-OSS  │
       │   20B    │     │  120B    │
       └──────────┘     └──────────┘
             |                |
             └───────┬────────┘
                     |
             Parallel Research
                     |
                     ▼
              ┌────────────┐
              │   WRITER   │
              │ Strong LLM │
              └────────────┘
                     |
                     ▼
              Final Answer
```

### How It Works

1. **Planning:** The planner receives the original question and breaks it into smaller, independent sub-questions.
2. **Complexity Classification:** Each sub-question is classified using a deterministic Python-based heuristic.
3. **Model Routing:** Simple questions are sent to the cheap model, while complex questions are sent to the strong model.
4. **Parallel Research:** Research sub-questions are processed concurrently using `ThreadPoolExecutor`.
5. **Synthesis:** The writer receives the research findings and combines them into one coherent answer.
6. **Performance Tracking:** The system records token usage, estimated cost, latency, provider information, and output truncation.

The architecture uses three LangGraph nodes: planner, research, and writer. Research tasks are processed concurrently within the research node rather than creating a separate graph node for every sub-question.

---

## 🛠️ Models and Provider Routing

The project uses LiteLLM Router to manage model selection and provider fallback.

| Task            | Primary Model             | Fallback Provider                                |
| --------------- | ------------------------- | ------------------------------------------------ |
| Cheap Research  | GPT-OSS 20B through Groq  | NVIDIA Nemotron 3.5 Lightning through OpenRouter |
| Strong Research | GPT-OSS 120B through Groq | NVIDIA Nemotron 3 Ultra through OpenRouter       |
| Planning        | Strong Model              | OpenRouter fallback                              |
| Final Synthesis | Strong Model              | OpenRouter fallback                              |

### Provider Fallback

Groq is configured as the primary provider, while OpenRouter is configured as the fallback.

The router uses:

- `num_retries=1`
- `timeout=120`
- Separate fallback configurations for cheap and strong model tiers.

This allows the application to switch providers when a primary model request fails, subject to the configured router behavior and provider availability.

---

## 🔀 Cost-Aware Routing: Deterministic Complexity Classification

One of the main design decisions in this project is using a deterministic heuristic instead of asking another LLM to classify every sub-question.

The `classify_complexity()` function examines the structure and wording of each sub-question.

### Routing Rules

A sub-question is classified as **strong** when it:

- Contains reasoning-related keywords such as `why`, `how does`, `compare`, `analyze`, `evaluate`, `justify`, or `trade-off`.
- Contains more than 22 words.
- Contains at least two occurrences of `and` or `or`.

Otherwise, it is classified as **cheap**.

```python
def classify_complexity(sub_question: str) -> str:
    q = sub_question.lower().strip()
    words = q.split()

    if any(keyword in q for keyword in _REASONING_KEYWORDS):
        return "strong"

    if len(words) > 22:
        return "strong"

    if len(re.findall(r"\b(?:and|or)\b", q)) >= 2:
        return "strong"

    return "cheap"
```

### Why Deterministic Routing?

Using another LLM to classify complexity would introduce additional token consumption, API cost, and latency.

A deterministic heuristic provides:

- No additional LLM classification calls.
- Predictable routing decisions.
- Lower classification overhead.
- Transparent and easy-to-debug logic.

**Trade-off:** A keyword-based heuristic cannot understand every question's actual reasoning difficulty. Some short but conceptually difficult questions may be classified as cheap. This remains an area for improvement.

---

## 📊 Benchmark Results

The routed pipeline was benchmarked against an always-strong-model baseline using **100 diverse research queries**.

Both approaches receive the same planner-generated sub-questions for each query, helping maintain a consistent comparison.

\<details> \<summary>\<strong>Latest benchmark summary\</strong>\</summary>

| Measurement                          |  Routed Pipeline | Always-Strong Baseline |
| ------------------------------------ | ---------------: | ---------------------: |
| Completed Queries                    |              100 |                    100 |
| Total Estimated Cost                 |  **$0.08312644** |            $0.11491710 |
| Average Cost per Query               |  **$0.00083126** |            $0.00114917 |
| Cumulative Model-Call Latency        | **1382.245 sec** |           1912.386 sec |
| Average Cumulative Latency per Query |   **13.822 sec** |             19.124 sec |
| Input Tokens                         |           81,231 |                 84,775 |
| Output Tokens                        |          113,561 |                125,385 |

\</details>

### Key Results

\<details> \<summary>\<strong>Cost and latency comparison\</strong>\</summary>

| Metric                                  |     Result |
| --------------------------------------- | ---------: |
| Estimated Cost Savings                  | **27.66%** |
| Cumulative Model-Call Latency Reduction | **27.72%** |

\</details>

### Routing Statistics

| Measurement                        |  Result |
| ---------------------------------- | ------: |
| Total Completed Queries            | 100/100 |
| Cheap Sub-Questions                |     165 |
| Strong Sub-Questions               |      86 |
| OpenRouter Research Fallback Calls |      11 |
| Truncated Routed Research Answers  |       3 |

### What These Results Show

Across the 100-query benchmark, the routed pipeline used fewer input and output tokens and achieved lower estimated API costs than the always-strong baseline.

The routing system assigned 165 sub-questions to the cheap tier and reserved the strong tier for 86 sub-questions.

The results demonstrate the potential of complexity-based model routing to reduce resource consumption while maintaining a structured research and synthesis workflow.

**Benchmark interpretation:** The latency values are cumulative model-call latency, calculated by summing the recorded planner, research, and writer call durations. Research calls in the routed pipeline execute concurrently, so these figures should not be interpreted as actual wall-clock execution time.

**Pricing note:** Cost values are estimates calculated using the pricing rates configured in `CONFIG["pricing"]`. They are useful for comparing the two pipelines under the same assumptions but should not be treated as verified provider billing totals.

---

## 🧪 Benchmark Design

The project includes a custom dataset of **100 research queries** covering several knowledge areas.

### Dataset Coverage

The queries cover topics including:

- Programming languages and software development.
- Computer science and data structures.
- Machine learning and artificial intelligence.
- Generative AI and LLM applications.
- Networking and cybersecurity.
- Databases and distributed systems.
- Science and technology.
- History and literature.

The questions are designed to contain a mixture of factual, explanatory, comparative, and reasoning tasks.

### Fair Comparison Method

For every original query:

1. The planner generates the sub-questions once.
2. The same sub-questions are passed to the routed pipeline.
3. The same sub-questions are passed to the always-strong baseline.
4. Both pipelines use the same writer implementation for final synthesis.
5. Token usage, estimated costs, and latency are recorded.
6. The completed comparison is saved to a checkpoint.

This design helps isolate the effect of research-stage model routing while keeping planning and synthesis consistent.

### Resumable Benchmarking

The benchmark runner supports:

- Configurable batch sizes.
- Saving progress after every completed query.
- Resuming from previously completed queries.
- Resetting the benchmark checkpoint.
- Generating an overall summary from completed results.

This avoids losing completed benchmark work if an API request fails or execution is interrupted.

---

## 💰 Performance and Cost Tracking

Each model call records:

| Field         | Description                                           |
| ------------- | ----------------------------------------------------- |
| `tokens_in`   | Input tokens consumed                                 |
| `tokens_out`  | Output tokens generated                               |
| `cost_usd`    | Estimated API cost                                    |
| `latency_sec` | Model-call duration                                   |
| `provider`    | Provider used for the response                        |
| `truncated`   | Whether the response ended because of the token limit |

The benchmark additionally calculates:

- Total routed and baseline costs.
- Cost savings percentage.
- Average cost per query.
- Cumulative model-call latency.
- Input and output token totals.
- Cheap and strong routing counts.
- OpenRouter fallback research calls.
- Truncated routed research answers.

---

## 🛠️ Challenges Overcome

Building this project involved addressing several practical challenges encountered while developing and testing LLM workflows.

### 1. Output Truncation

**Problem:**

The initial token limits were too small for the strong model's research and reasoning responses. Some answers were cut off before completing their explanations.

**Solution:**

- Increased the cheap model's maximum output tokens to 512.
- Increased the strong model's maximum output tokens to 2048.
- Implemented `_was_truncated()` using the response's `finish_reason`.
- Added a `truncated` field to research results and performance metrics.

This made it possible to detect incomplete model responses instead of silently treating them as complete answers.

### 2. Rate Limits and Provider Failures

**Problem:**

API rate limits and provider failures can interrupt a multi-step research workflow, especially when several research calls are executed concurrently.

**Solution:**

- Integrated LiteLLM Router for centralized model management.
- Configured one router retry.
- Added OpenRouter as a fallback provider for both model tiers.
- Configured a request timeout of 120 seconds.

This improved the pipeline's ability to handle provider failures without depending entirely on a single API provider.

### 3. Oversized Synthesis Prompts

**Problem:**

Passing complete research answers to the writer could create unnecessarily large synthesis prompts, increasing token consumption and the possibility of hitting provider limits.

**Solution:**

Each research answer is limited to approximately 600 characters when constructing the writer's context.

```python
f"Answer: {result['answer'][:600]}"
```

This keeps the synthesis context more controlled while preserving the main findings from each research task.

### 4. Planner JSON Parsing

**Problem:**

The planner is expected to return a JSON array of sub-questions. However, an LLM may occasionally return malformed JSON or an unexpected response.

**Solution:**

Implemented JSON parsing with exception handling. If the planner response is invalid or empty, the system falls back to using the original user query as a single sub-question.

This prevents malformed planner output from immediately crashing the workflow.

### 5. Fair Routed-versus-Baseline Comparison

**Problem:**

Comparing two pipelines using different planner outputs could make it difficult to determine whether the results came from model routing or different question decomposition.

**Solution:**

The benchmark runs the planner once for each original query and passes the same sub-questions and planner metrics to both pipelines.

This makes the comparison more consistent and focuses the experiment on the research-stage routing strategy.

### 6. Interrupted Benchmark Runs

**Problem:**

Running a large benchmark requires many API calls. If execution stops midway, starting again from the beginning wastes time and API resources.

**Solution:**

Implemented a resumable JSON checkpoint system that saves every completed query using atomic file replacement.

The benchmark can continue from the remaining unfinished queries instead of repeating completed work.

---

## ⚠️ Known Limitations

- **Heuristic misclassification:** Keyword and question-length rules cannot perfectly identify reasoning difficulty. Some complex questions may be routed to the cheap model.
- **Illustrative pricing:** The configured pricing table is used for estimated cost comparisons and may differ from actual provider billing.
- **Provider availability:** Fallback behavior depends on the availability, limits, and compatibility of the configured OpenRouter models.
- **Latency interpretation:** The benchmark reports cumulative model-call latency, not actual end-to-end wall-clock execution time.
- **No persistent answer cache:** Repeated or overlapping research questions are not cached across benchmark runs.
- **Research answer truncation:** A limited number of routed research answers may still reach the configured output-token limit.

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vivek-yadav-creator/Multi-Agent-Assitant.git
cd Multi-Model
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
OPENROUTER_API_KEY=your_openrouter_api_key
```

Groq is configured as the primary provider, while OpenRouter is configured as the fallback.

Keep your API keys private and never commit your `.env` file to GitHub.

### 5. Run a Single Research Query

```bash
python backend.py
```

This runs the example query defined in `backend.py` and displays the planner's sub-questions, research results, final answer, estimated cost, and latency.

### 6. Run the Benchmark

Run the benchmark with the default batch size of five:

```bash
python benchmark.py
```

Run the next ten unfinished queries:

```bash
python benchmark.py --batch-size 10
```

Run up to 100 unfinished queries:

```bash
python benchmark.py --batch-size 100
```

Reset the checkpoint and start a fresh benchmark:

```bash
python benchmark.py --reset
```

---

## 📁 Project Structure

```text
Multi-Agent-Research-Assistant/
│
├── backend.py                  # LangGraph workflow, model routing,
│                               # complexity classification and tracking
|
|__ app.py                      #Frontend 
│
├── baseline.py                 # Always-strong-model baseline
│
├── benchmark.py                # Resumable routed-vs-baseline benchmark
│
├── querys.py                   # 100 research benchmark queries
│
├── benchmark_checkpoint_2.json # Per-query benchmark checkpoint
│
├── benchmark_summary_2.json    # Overall benchmark summary
│
├── requirements.txt            # Python dependencies
│
├── .env                        # API keys (not committed)
│
└── README.md
```

---

## 📚 What I Learned

Through this project, I gained practical experience with:

- Designing multi-agent workflows using LangGraph.
- Decomposing complex questions into smaller research tasks.
- Implementing cost-aware LLM routing strategies.
- Integrating multiple LLM providers using LiteLLM Router.
- Implementing provider fallback mechanisms.
- Executing independent research tasks concurrently with Python's `ThreadPoolExecutor`.
- Tracking token usage, estimated API costs, and model-call latency.
- Handling malformed LLM output and response truncation.
- Designing fair baseline comparisons.
- Building resumable benchmarking pipelines.
- Evaluating performance across a diverse 100-query dataset.

---

## 🔮 Future Improvements

- Replace the keyword-based complexity heuristic with a lightweight learned classifier.
- Experiment with additional cheap and strong model combinations.
- Add caching for repeated research questions.
- Measure actual end-to-end wall-clock latency separately from cumulative model-call latency.
- Add automated answer-quality evaluation to the benchmark.
- Explore adaptive routing based on previous model performance.
- Improve research answer verification and source attribution.

---

## 🎯 Project Objective

The objective of this project was to explore how intelligent model selection can make multi-agent LLM applications more cost-aware and efficient.

Rather than sending every sub-question to the strongest available model, the system uses deterministic complexity-based routing and compares its performance against an always-strong-model baseline.

The 100-query benchmark provides measurable evidence of the resulting differences in estimated API cost, token consumption, and cumulative model-call latency.

This project reflects my practical learning in **Generative AI, LLM orchestration, multi-agent systems, model routing, and performance benchmarking**.

---

**Built with Python | LangGraph | LiteLLM | Groq | OpenRouter**

