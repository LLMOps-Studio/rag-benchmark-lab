<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="72">
  </picture>
</p>

# evenbeam-rag

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly rag-benchmark-lab._

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-ChromaDB_%7C_Ollama_%7C_MLflow-purple)

> Flagship laboratory of the [Evenbeam labs](../evenbeam-platform) ecosystem — grid-searches RAG configuration (chunk size, chunk overlap, embedding/generation model) and reports hardware-aware, MLflow-tracked quality and latency metrics.

## Problem & Goal

RAG pipeline quality depends on chunking parameters and model choice in ways that aren't obvious without empirical testing, and on constrained edge hardware (this lab is developed against a 4GB-VRAM GPU) the latency/VRAM tradeoff matters as much as raw accuracy. This lab automates that grid search: give it a knowledge base and a set of test queries, and it evaluates every combination of chunk size × chunk overlap × model, scoring each run for faithfulness, relevance, latency, VRAM usage, and token throughput.

## Architecture

```mermaid
flowchart LR
    Input["raw_text +<br/>test_queries +<br/>chunk_sizes × overlaps × models"] --> Runner["RAGBenchmarkRunner<br/>.run_grid_benchmark()"]
    Runner --> Ingest["RAGPipeline.ingest_documents()<br/>chunk + embed"]
    Ingest --> Chroma[("ChromaDB<br/>vector store")]
    Runner --> Query["RAGPipeline.answer_query()<br/>per test query"]
    Query --> Chroma
    Query --> Ollama[("Ollama<br/>local LLM")]
    Query --> Eval["LLMEvaluator<br/>faithfulness / relevance"]
    Eval --> Summary["results_summary<br/>(context + response +<br/>metrics per run)"]
    Summary -.->|log_metrics| MLflow[("📈 MLflow")]
```

Each grid cell (`chunk_size` × `chunk_overlap` × `model`) reads the ChromaDB collection of its text and chunk settings. The collection name comes from the sha256 of the text, `chunk_size` and `chunk_overlap`: runs do not mix contexts, and a second run on the same text and settings does not embed the chunks again. The report gives:

- **Quality**: `avg_faithfulness`, `avg_relevance` (via `evenbeam_sdk.eval.evaluator.LLMEvaluator`)
- **Judge**: `judge_model`, `judge_calls`, `judge_latency_p50`, `judge_latency_p95`, `judge_prompt_tokens`, `judge_completion_tokens`. Send `judge_model` with `/benchmark` to choose the judge; without it the lab uses the default model. The judge figures are a cost of the evaluation, apart from the model under test.
- **Hardware profiling**: `avg_tps` (tokens/sec, derived from Ollama's `eval_count` / `eval_duration`), `avg_ttft_ms` (time-to-first-token, from `prompt_eval_duration`), and `vram_mb` (via `nvidia-smi`)
- **Contract fields**: `context` / `response` from the run's last query, so downstream DAG nodes (e.g. `FaithfulnessRelevanceScorerNode` in Evenbeam) have real content to re-score rather than empty strings

## Two Evaluation Modes

| Endpoint | Purpose |
|---|---|
| `POST /benchmark` | Grid search over chunking/model combinations against ad-hoc test queries — exploratory tuning |
| `POST /batch-evaluate` | Regression test against a fixed **golden dataset** (`data/benchmark/golden_dataset.json`, sourced from SQuAD v2.0 via `scripts/prepare_squad.py`), scores every answer with a configurable scorer (`contains`, `exact`, `label_set`, `regex`, `json_field`) and reports the pass rate with a Wilson 95% CI plus paired McNemar tests between models — this is the CI-style regression check |
| `POST /retrieve` | The retrieval step alone: for each query, the `top_k` nearest chunks of the text. The collection of the text and chunk settings is made once and reused. The `retrieve` node of Evenbeam uses it to put a context into each dataset item. |

## Quick Start

```bash
# 1. Bring up shared infra (Ollama, Chroma, MLflow)
cd ../evenbeam-platform && docker compose up -d ollama chromadb mlflow

# 2. Install
cd ../evenbeam-rag
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -e .

# 3. (Optional) regenerate the golden dataset
python scripts/prepare_squad.py

# 4. Run the API
uvicorn rag_benchmark_lab.api:app --reload --port 8002
```

Or as part of the full stack: `docker compose up --build` from `evenbeam-platform` (see the [platform README](../evenbeam-platform/README.md)).

Interact with it either directly via `curl`/the API docs at `http://localhost:8002/docs`, or through the **RAG Benchmark Lab** / **Batch Evaluation Lab** tabs in the [Studio UI](../evenbeam-ui).

## Extension Points

- **LLM Provider**: swap Ollama for a cloud endpoint via `evenbeam_sdk.client.factory.get_llm_client` / `BaseLLMClient`.
- **Vector store**: `RAGPipeline` wraps `ChromaClient`; swapping to FAISS or Qdrant means implementing the same thin interface.
- **Scorers**: add a scorer in `rag_benchmark_lab/scoring.py` and its name to `ScorerName`; `/batch-evaluate` selects it per request via `scorer.name`.

## Dataset Licence

`data/benchmark/golden_dataset.json` contains text from SQuAD v2.0 (Wikipedia). It is licensed under CC BY-SA 4.0, not under this repository's MIT licence. See [`data/LICENSE`](data/LICENSE) and [`data/NOTICE`](data/NOTICE).

## Known Limitations

- Grid search runs sequentially — an N×M×K grid takes N×M×K sequential inference passes, no parallelism yet.
- VRAM measurement via `nvidia-smi` assumes an NVIDIA GPU is present; it degrades to `0.0` silently otherwise (see `get_vram_usage_mb`).

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
