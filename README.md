# TeXRAG

TeXRAG is a research-oriented Retrieval-Augmented Generation system for LaTeX-based scientific documents. It parses `.tex` projects into section-aware chunks, builds a lightweight knowledge graph from document structure and LaTeX references, stores chunks in per-document Chroma vector databases, and supports graph-aware querying over technical source material.

The project is designed for scientific papers, technical reports, and mathematical notes where ordinary text chunking loses useful structure such as sections, labels, references, formulas, and cross-document relationships.

## Key Features

- LaTeX-aware parsing for `.tex` files and nested project folders.
- Hybrid chunking that respects section hierarchy while enforcing approximate token limits.
- Extraction of `\label{...}` and `\ref{...}` anchors for explicit graph edges.
- Knowledge graph construction with reference, section-flow, and optional LLM-generated semantic edges.
- Per-document Chroma collections backed by SentenceTransformer embeddings.
- Multi-document retrieval with graph metadata attached to each chunk.
- LLM provider abstraction for Google Gemini, Groq, and local Ollama models.
- Scriptable pipeline for building graph exports and vector stores from a folder of papers.

## Architecture

The maintained Graph RAG workflow is organized around four stages:

```text
LaTeX files
  -> src/parsing/tex_parser.py
  -> src/graph/graph_builder.py
  -> src/storage/embedder.py
  -> scripts/unstructured_tex/query_multi_doc_graph.py
```

### Core Components

| Component | Purpose |
| --- | --- |
| `LaTeXParser` | Parses `.tex` files, detects section hierarchy, extracts labels/references, and produces `LaTeXChunk` objects. |
| `GraphBuilder` | Converts chunks into graph nodes and creates `ref`, `section_hierarchy`, and optional `semantic` edges. |
| `MultiDocumentVectorDB` | Creates one Chroma collection per document and stores chunks with rich graph metadata. |
| `MultiDocumentQueryEngine` | Loads graph/vector state and delegates retrieval plus synthesis to the research-agent orchestration layer. |
| `agent_core` | Initializes and calls the configured LLM provider. |

## Repository Layout

```text
TeXRAG/
  conf/                         Global configuration
  markdown/                     Existing design and architecture notes
  scripts/
    unstructured_tex/           Main Graph RAG build/query scripts
    structured_tex/             Legacy/experimental structured extraction scripts
    ui/                         Streamlit prototype
  src/
    agents/                     LLM-backed agents and research orchestration
    graph/                      Knowledge graph construction
    parsing/                    LaTeX parser and chunk data model
    query/                      Retrieval agent prototypes
    storage/                    Chroma vector database integration
  TeXFiles/                     Example LaTeX corpora
  Graphs/                       Generated graph JSON outputs
  VectorDB/                     Generated Chroma stores
```

`Graphs/`, `VectorDB/`, `scientific_rag_db/`, and `vector-databases/` are generated or local data directories. Keep them out of source control unless you intentionally want to version a small reproducible fixture.

## Requirements

- Python 3.10+
- A working C/C++ toolchain may be required by some vector/ML dependencies on fresh machines.
- One supported LLM backend:
  - Google Gemini with `GEMINI_API_KEY` or `GOOGLE_API_KEY`
  - Groq with `GROQ_API_KEY`
  - Ollama running locally

Install Python dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Configuration

Runtime settings live in `conf/conf.py` under `SYSTEM_CONFIG`.

Important fields:

| Setting | Description |
| --- | --- |
| `model_provider` | LLM provider: `google`, `groq`, or `ollama`. |
| `model_name` | Provider-specific model name. |
| `input_folder` | Folder containing the `.tex` files to index. |
| `output_graph_path` | Destination for graph JSON exports. |
| `db_root_path` | Destination for per-document Chroma databases. |
| `embedding_model` | SentenceTransformer model used by Chroma. |
| `max_tokens_per_chunk` | Approximate target chunk size. |
| `build_semantic_edges` | Enables LLM-based semantic edge generation. This can be slow and costly. |

Recommended `.env` values:

```env
GEMINI_API_KEY=your_google_key
GOOGLE_API_KEY=your_google_key
GROQ_API_KEY=your_groq_key
MODEL_PROVIDER=google
FOLDER=./TeXFiles/EquiJump
```

The code currently reads both `GEMINI_API_KEY` and `GOOGLE_API_KEY` in different entry points. Setting both to the same Google key avoids surprises while the configuration layer is being consolidated.

## Quick Start

1. Place one or more `.tex` files under the folder configured by `SYSTEM_CONFIG["input_folder"]`.

2. Build the graph and vector database:

```bash
python scripts\unstructured_tex\build_multi_doc_graph.py
```

The script's current `__main__` block enables semantic edge generation. For routine indexing, set `build_semantic_edges=False` in that file or call `build_multi_document_graph(...)` programmatically as shown below.

This pipeline:

- Parses all `.tex` files recursively.
- Builds graph nodes and edges.
- Creates per-document Chroma collections.
- Exports `complete_graph.json`, per-document graph files, and collection metadata.

3. Query the indexed corpus:

```bash
python scripts\unstructured_tex\query_multi_doc_graph.py
```

The query script starts an interactive terminal loop. Type `exit` to stop.

## Programmatic Usage

Build an index from Python:

```python
from conf.conf import SYSTEM_CONFIG
from scripts.unstructured_tex.build_multi_doc_graph import build_multi_document_graph

vector_db, chunks, graph = build_multi_document_graph(
    input_folder=SYSTEM_CONFIG["input_folder"],
    output_graph_path=SYSTEM_CONFIG["output_graph_path"],
    db_root_path=SYSTEM_CONFIG["db_root_path"],
    config=SYSTEM_CONFIG,
    build_semantic_edges=False,
)
```

Query an existing index:

```python
import os
from conf.conf import SYSTEM_CONFIG
from scripts.unstructured_tex.query_multi_doc_graph import MultiDocumentQueryEngine

graph_json_path = os.path.join(
    SYSTEM_CONFIG["output_graph_path"],
    "complete_graph.json",
)

engine = MultiDocumentQueryEngine(
    db_root_path=SYSTEM_CONFIG["db_root_path"],
    graph_json_path=graph_json_path,
    config=SYSTEM_CONFIG,
)

answer = engine.query("What assumptions are made in the method section?", doc_id="main")
print(answer)
```

## Generated Outputs

After a successful build, expect:

```text
Graphs/<collection>/knowledge_graphs/
  complete_graph.json
  graph_<doc_id>.json
  collection_metadata.json

VectorDB/<collection>/rag_db/
  doc_<doc_id>/
    chroma.sqlite3
    ...
```

Each graph node corresponds to a parsed chunk. Each edge records a relationship such as an explicit LaTeX reference or sequential section context.

## LLM Providers

`src/agents/agent_core.py` exposes a single `init_model` / `call_model` interface over multiple backends.

### Google Gemini

```python
SYSTEM_CONFIG["model_provider"] = "google"
SYSTEM_CONFIG["model_name"] = "gemini-2.5-flash"
```

Set `GEMINI_API_KEY` or provide `api_key` in `SYSTEM_CONFIG`.

### Groq

```python
SYSTEM_CONFIG["model_provider"] = "groq"
SYSTEM_CONFIG["model_name"] = "<groq-model-name>"
```

Set `GROQ_API_KEY`.

### Ollama

```python
SYSTEM_CONFIG["model_provider"] = "ollama"
SYSTEM_CONFIG["model_name"] = "phi:latest"
SYSTEM_CONFIG["ollama_url"] = "http://localhost:11434/api/generate"
```

Make sure Ollama is installed and the target model is available locally.

## Development Notes

- The main maintained path is the multi-document Graph RAG pipeline in `scripts/unstructured_tex` plus `src/parsing`, `src/graph`, and `src/storage`.
- `scripts/structured_tex`, `remove/`, and some top-level legacy imports are experimental or migration-era code.
- The Streamlit app in `scripts/ui/streamlit_app.py` is a prototype and may require import-path cleanup before use.
- Semantic edge building calls an LLM repeatedly. Keep it disabled for routine indexing unless you explicitly need those edges.

## Troubleshooting

### No documents are parsed

Check that `SYSTEM_CONFIG["input_folder"]` points to a real folder and that it contains `.tex` files.

### LLM initialization fails

Confirm that `model_provider`, `model_name`, and the matching environment variable are set. For Google, set both `GEMINI_API_KEY` and `GOOGLE_API_KEY` if you are using multiple scripts.

### Chroma collection appears empty

Re-run the build pipeline and confirm that parsing reports nonzero chunks. Also check that `db_root_path` is the same path used by the query script.

### Imports fail when running scripts

Run commands from the repository root:

```bash
cd C:\Users\vic-b\Documents\Victors\Projects\TeXRAG
python scripts\unstructured_tex\build_multi_doc_graph.py
```

## Roadmap

- Consolidate legacy and maintained import paths.
- Add a package definition (`pyproject.toml`) and command-line entry points.
- Move generated vector stores and graph exports behind a configurable output directory.
- Add automated tests for parsing, graph construction, and retrieval.
- Stabilize the Streamlit app against the current `src/query` package layout.
