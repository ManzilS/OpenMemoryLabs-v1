# OpenMemoryLabs

**A lab for building and measuring RAG and long-term agent-memory techniques: hybrid BM25/vector retrieval, cross-encoder reranking, HyDE, knowledge-graph context, token budgets, and two graph memory systems (TEEG and PRISM), with an evaluation harness to compare them.**

[![CI](https://github.com/ManzilS/OpenMemoryLabs-v1/actions/workflows/ci.yml/badge.svg)](https://github.com/ManzilS/OpenMemoryLabs-v1/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

---

## The question

> **Given a fixed agent task, which retrieval and memory design actually improves answers, and what does it cost in tokens and latency?**

"Give your agent memory" covers a dozen different designs: flat vector stores, hybrid search, reranking, query rewriting, knowledge graphs, evolving note graphs. They don't cost the same and they don't fail the same way. OpenMemoryLabs puts them behind common interfaces so each one can be switched on or off and measured.

## What's in it

| Area | What it does | Where |
|---|---|---|
| Ingest | Parse, chunk, optional T5/LLM summaries, optional entity graph (REBEL or LLM) | `oml/ingest` |
| Storage | Swappable backends: in-memory, SQLite, LanceDB | `oml/storage` |
| Retrieval | BM25, vector, hybrid with an `alpha` weight, cross-encoder rerank, HyDE, 1-hop graph context | `oml/retrieval` |
| Context | Token-budgeted context assembly | `oml/memory`, `oml/retrieval` |
| TEEG memory | LLM distils text into atomic notes, resolves contradictions, links related notes, and retrieves by graph traversal | `oml/memory/teeg_pipeline.py` |
| PRISM memory | TEEG plus MinHash near-duplicate gating, delta storage for notes that extend others, and batching to cut LLM calls and context tokens | `oml/memory/prism_pipeline.py` |
| LLMs | Provider factory: `mock`, Ollama, OpenAI, Gemini | `oml/llm` |
| Evaluation | Registered tasks: `retrieval_precision`, `faithfulness`, `lost-in-middle`, `cost_latency`, `oml_vs_rag`, `global_trends`, `ablations` | `oml/eval` |
| Interfaces | Typer CLI (`oml`), FastAPI service, Streamlit UI with a visual pipeline composer | `oml/app`, `oml/api` |

Architecture details are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and a step-by-step walkthrough is in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Quickstart

Requires Python 3.12. Runs fully offline with the `mock` model; use Ollama for real answers.

```bash
git clone https://github.com/ManzilS/OpenMemoryLabs-v1
cd OpenMemoryLabs-v1
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# ingest a tiny built-in dataset
oml ingest --demo

# hybrid search; alpha 0.0 = BM25 only, 1.0 = vector only
oml query "What is TEEG?" --top-k 5 --alpha 0.5 --show-tokens
oml query "What is TEEG?" --alpha 0.5 --no-rerank
oml query "What is TEEG?" --alpha 0.5 --hyde

# run an evaluation task
oml eval retrieval_precision
oml eval ablations --limit 10

# TEEG / PRISM memory
oml teeg-ingest --help
oml prism-ingest --help

# UI and API
oml ui
oml api --port 8000
```

Set `OML_MODEL` (for example `ollama:qwen3:4b`) to choose the model, and `OML_STORAGE` to choose the backend. Defaults live in `oml.yaml`.

## Results

Qualitative findings so far are in [reports/EXPERIMENTS.md](reports/EXPERIMENTS.md), run with Ollama `qwen3:4b` on a Frankenstein test corpus:

- **Hybrid retrieval (alpha 0.5)** ranked the right passage first more consistently than BM25-only or vector-only. BM25 alone missed purely conceptual queries; vectors alone sometimes missed exact names.
- **Cross-encoder reranking** fixed relational queries that bi-encoder retrieval got slightly wrong, at the cost of extra latency per query.
- **LanceDB** was simpler to run than SQLite + FAISS; SQLite + FAISS stays the zero-dependency fallback.

A quantitative benchmark on a public dataset (recall@k, nDCG@10, tokens per answer, p50/p95 latency per configuration) is the next milestone. See [reports/BEST_SYSTEM_ARCHITECTURE.md](reports/BEST_SYSTEM_ARCHITECTURE.md) for how the techniques are meant to combine.

## Testing

```bash
OML_STORAGE=memory OML_MODEL=mock pytest
```

The CI workflow (`.github/workflows/ci.yml`) runs Ruff, mypy and the test suite with coverage.

## History

This repository collects work that started in earlier private versions of OpenMemoryLab in January 2026. See [docs/CHANGELOG.md](docs/CHANGELOG.md).

## License

[Apache 2.0](LICENSE)

## About

Built by [Manzil "Nick" Sapkota](https://github.com/ManzilS), open to AI/ML engineer roles. [Email](mailto:manzilsapkota@gmail.com) · [LinkedIn](https://www.linkedin.com/in/manzilsapkota/)
