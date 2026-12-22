<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# evenbeam-rag

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**Finds the RAG settings (chunk size, chunk overlap, model) that give the best quality and latency on your text.**

> This README uses ASD-STE100 Simplified Technical English.

## How it works

```mermaid
flowchart LR
    Input["text, queries,<br/>chunk sizes × overlaps × models"] --> Grid["grid run"]
    Grid --> Chroma[("ChromaDB<br/>one collection per text and chunk setting")]
    Grid --> GW["evenbeam-gateway"]
    Grid --> Judge["LLM judge<br/>faithfulness, relevance"]
    Grid -.-> MLflow["MLflow"]
```

Each grid cell reads the ChromaDB collection of its text and chunk settings. The collection name comes from the sha256 of the text, `chunk_size` and `chunk_overlap`. Thus runs do not mix contexts, and a second run on the same text does not embed the chunks again.

## API

| Method and path | Function |
|---|---|
| `POST /benchmark` | The grid: each `chunk_size` × `chunk_overlap` × `model` on your queries. Gives `avg_faithfulness`, `avg_relevance`, tokens per second, time to first token and VRAM (NVIDIA only; else `0.0`). `judge_model` selects the judge; the judge calls, latency and tokens are given apart from the model under test. |
| `POST /batch-evaluate` | Regression test on a golden set with a scorer (`contains`, `exact`, `label_set`, `regex`, `json_field`). Gives the pass rate with its Wilson 95% interval and paired McNemar tests between models. |
| `POST /retrieve` | The retrieval step alone: the `top_k` nearest chunks of the text for each query. |
| `POST /extract-document` | The text of an uploaded PDF or text file. |
| `GET /health` | Liveness. |

The grid runs one cell after the other, with no parallel calls.

## In Evenbeam

The RAG page of evenbeam-ui has the upload, the grid and the trade-off chart. The Workflow Studio nodes are `rag_benchmark` and `retrieve`.

## Dataset license

`data/benchmark/golden_dataset.json` contains text from SQuAD v2.0 (Wikipedia). It is licensed under CC BY-SA 4.0, not under the Apache License 2.0 of this repository. See [`data/LICENSE`](data/LICENSE) and [`data/NOTICE`](data/NOTICE). `scripts/prepare_squad.py` makes the file again.

## Run alone

```bash
pip install -e ".[dev]"
export OLLAMA_HOST=http://localhost:8080 LLM_API_KEY=<gateway key>
uvicorn rag_benchmark_lab.api:app --reload --port 8002
```

All model calls go through [evenbeam-gateway](https://github.com/evenbeam/evenbeam-gateway). In the platform stack, the compose profile `lab-rag` starts the lab (`make up STACK="core ollama lab-rag"`). The API docs are at `http://localhost:8002/docs`.

## Tests

```bash
pytest -q
```

The tests use fakes for the model and the stores. They need no GPU and no model server.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
