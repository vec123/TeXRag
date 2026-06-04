# Multi-Document Graph RAG System

A sophisticated retrieval-augmented generation (RAG) framework for scientific LaTeX documents with graph-aware querying, cross-document bridge detection, and per-document vector databases.

## 🎯 Overview

Transform raw `.tex` files (like those in `TeXFiles/EquiJump` and `TeXFiles/TransferableWavefunction`) into a unified knowledge graph while maintaining document-level isolation and enabling cross-document synthesis.

### Key Features

- **Hybrid Chunking**: Respects LaTeX section structure while enforcing token limits
- **Graph Structure**: Nodes are chunks, edges are:
  - **Explicit anchors**: `\ref{}` and `\label{}` tags from LaTeX
  - **Hierarchical**: Section parent-child relationships
  - **Semantic** (optional): LLM-detected conceptual relationships
- **Per-Document Collections**: Each document gets a separate Chroma vector store
- **Cross-Document Queries**: Query multiple documents simultaneously
- **Bridge Detection**: Find conceptual connections between documents
- **Graph-Aware Retrieval**: Re-rank results based on node importance in the knowledge graph

---

## 📂 Architecture

### New Modules

| Module | Purpose |
|--------|---------|
| `src/tex_parser.py` | Parse raw .tex files with hybrid chunking and structure awareness |
| `src/graph_builder.py` | Build knowledge graph with `\ref{}` anchors and edge types |
| `src/multi_doc_embedder.py` | Manage per-document Chroma collections |
| `src/multi_doc_query_engine.py` | Query engine with synthesis and bridge detection |
| `build_multi_doc_graph.py` | Orchestration script for full pipeline |
| `demo_multi_doc_rag.py` | Example usage and demos |

### Data Flow

```
TeXFiles/
   ├── EquiJump/
   │   └── *.tex ──┐
   ├── TransferableWavefunction/
   │   └── *.tex ──┼──→ LaTeXParser ──→ [Chunks with structure]
   └── ...         │                          │
                   │                          ▼
                   │                    GraphBuilder ──→ [Nodes + Edges]
                   │                          │
                   │                          ▼
                   └──→ MultiDocumentVectorDB ──→ scientific_rag_db/
                        (per-document collections)
                        + knowledge_graphs/ (JSON exports)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

Ensure the new modules are available (they're already in `src/`):

```bash
pip install -r requirements.txt
```

### 2. Run the Full Pipeline

```python
from build_multi_doc_graph import build_multi_document_graph
from conf.conf import SYSTEM_CONFIG

# Build graph and ingest into vector DBs
vector_db, all_chunks, graph_builder = build_multi_document_graph(
    input_folder="./TeXFiles",
    output_graph_path="./knowledge_graphs",
    db_root_path="./scientific_rag_db",
    config=SYSTEM_CONFIG,
    build_semantic_edges=False,  # Set True for LLM-based edge detection
)
```

### 3. Query the System

```python
from src.multi_doc_query_engine import MultiDocumentQueryEngine

query_engine = MultiDocumentQueryEngine(vector_db, graph_builder)

# Query all documents
results = query_engine.query_all_documents(
    query_text="What is the main methodology?",
    n_results_per_doc=5
)

# Synthesize across documents
synthesis = query_engine.query_with_synthesis(
    query_text="Compare approaches in different papers",
    doc_ids=["equijump", "transfer_operators"]
)

# Find bridges between documents
bridges = query_engine.find_bridges_between_documents(
    doc_id_1="equijump",
    doc_id_2="transfer_operators"
)
```

### 4. Run the Demo

```bash
python demo_multi_doc_rag.py
```

---

## 📖 Configuration

### Key Settings in `conf/conf.py`

```python
# Hybrid Chunking
"max_tokens_per_chunk": 1000          # Target chunk size
"tokens_per_word": 1.3                 # Token estimation ratio

# Vector Database
"embedding_model": "sentence-transformers/all-MiniLM-L12-v2"
"db_path": "./google_vector_db"        # Legacy, not used by multi-doc system
"db_root_path": "./scientific_rag_db"  # New: root for per-doc collections

# Graph Building
"build_semantic_edges": False          # LLM-based relationship detection (expensive)
"max_edges_per_chunk": 3               # For semantic edge detection
```

---

## 🔗 Graph Structure

### Node Format

```python
@dataclass
class GraphNode:
    node_id: str                    # "equijump_chunk_0001"
    text: str                       # Full chunk text
    doc_id: str                     # "equijump"
    section_hierarchy: List[str]    # ["1. Introduction", "1.1 Motivation"]
    label_tags: List[str]           # From \label{} tags
    token_count: int                # Estimated tokens
```

### Edge Types

| Type | Source | Description |
|------|--------|-------------|
| `ref` | LaTeX `\ref{label}` tags | Explicit cross-references (weight: 1.0) |
| `section_hierarchy` | Document structure | Sequential chunks in same section (weight: 0.8) |
| `semantic` | LLM analysis | Conceptual relationships (weight: 0.6) |

### Export Formats

**Complete graph**: `knowledge_graphs/complete_graph.json`
**Per-document graphs**: `knowledge_graphs/graph_{doc_id}.json`
**Metadata index**: `knowledge_graphs/collection_metadata.json`

---

## 🎯 Use Cases

### 1. Single-Document Question Answering
```python
result = query_engine.query_single_document(
    doc_id="equijump",
    query_text="What are the ablation study results?",
    n_results=5
)
```

### 2. Cross-Document Comparison
```python
synthesis = query_engine.query_with_synthesis(
    query_text="Compare transfer operators in these papers",
    doc_ids=["transfer_operators", "equijump"]
)
# Returns: LLM-synthesized comparison with attribution
```

### 3. Discovering Research Connections
```python
bridges = query_engine.find_bridges_between_documents(
    doc_id_1="equijump",
    doc_id_2="transfer_operators",
    similarity_threshold=0.7
)
# Returns: Shared concepts and high-similarity chunks
```

### 4. Contextual Retrieval
```python
chunk_data = query_engine.get_chunk_with_neighbors(
    doc_id="equijump",
    chunk_id="equijump_chunk_0042"
)
# Returns: Chunk + all graph neighbors (outgoing/incoming edges)
```

---

## 📊 Output Structure

```
knowledge_graphs/
├── complete_graph.json          # All nodes and edges
├── graph_equijump.json          # Per-document graph
├── graph_transfer_operators.json
├── ...
└── collection_metadata.json     # Metadata index

scientific_rag_db/
├── doc_equijump/
│   └── chroma.sqlite3          # Vector embeddings
├── doc_transfer_operators/
│   └── chroma.sqlite3
└── ...
```

---

## 🔬 Advanced: Semantic Edge Detection

To enable LLM-based semantic edge detection (finds conceptual relationships):

```python
vector_db, chunks, graph = build_multi_document_graph(
    input_folder="./TeXFiles",
    build_semantic_edges=True  # ⚠️ Expensive! Calls LLM for each chunk pair
)
```

This adds edges like:
- `extends`: Chunk B builds on concepts in Chunk A
- `contrasts`: Chunk B provides an alternative to Chunk A
- `depends_on`: Chunk B requires understanding from Chunk A
- `exemplifies`: Chunk B provides examples of Chunk A

**Note**: Semantic edges are expensive (O(n²) LLM calls). Start with `False` and enable selectively.

---

## 💾 Vector Database Details

### Per-Document Collections

Each document gets its own Chroma collection with:
- **IDs**: `doc_id_chunk_id`
- **Documents**: Full chunk text
- **Metadata**: Rich context (sections, labels, refs, edges)

### Metadata Fields

```python
{
    "doc_id": "equijump",
    "chunk_id": "equijump_chunk_0001",
    "section_hierarchy": "1. Introduction > 1.1 Motivation",
    "section_count": 2,
    "token_count": 456,
    "has_labels": True,
    "label_tags": "intro|motivation",
    "ref_tags": "eq:loss|theorem:1",
    "outgoing_edges": "equijump_chunk_0002|equijump_chunk_0005",
    "incoming_edges": "equijump_chunk_0000",
    "edge_types": "ref|section_hierarchy"
}
```

---

## 🔧 Troubleshooting

### No chunks found
- Check LaTeX file format (ensure `\section{}` commands)
- Verify UTF-8 encoding
- Check for LaTeX comment syntax `%`

### Missing cross-references
- Verify `\label{X}` and `\ref{X}` tags exist in .tex files
- Case-sensitive: `\ref{Theorem1}` won't match `\label{theorem1}`
- References across files won't be detected (each document processed separately)

### Slow inference
- Disable semantic edges: `build_semantic_edges=False`
- Reduce `max_tokens_per_chunk` for more chunks but faster processing
- Use a smaller embedding model

---

## 📝 Future Enhancements

- [ ] Cross-document `\ref{}` resolution (inter-document citations)
- [ ] Graph visualization (Cytoscape.js)
- [ ] Advanced ranking (PageRank on graph)
- [ ] Multi-hop reasoning with LLM
- [ ] Document clustering (group similar documents)
- [ ] Citation network analysis

---

## 🤝 Integration with Existing Code

The new system is **backward compatible**. Legacy code still works:
- Old vector DBs in `./latex_vector_db` are untouched
- `build_graph.py` still works with pre-structured nodes
- New system uses separate `./scientific_rag_db`

To migrate to the new system:
1. Run `build_multi_doc_graph.py` on raw .tex files
2. Update queries to use `MultiDocumentQueryEngine`
3. Legacy modules can coexist during transition

---

## 📚 Example Workflows

See `demo_multi_doc_rag.py` for complete examples of:
1. Building graphs from raw .tex
2. Single-document queries
3. Multi-document queries
4. Bridge detection
5. Graph-aware context retrieval

---
