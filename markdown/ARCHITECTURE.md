# System Architecture Overview

Complete technical architecture of the Multi-Document Graph RAG system.

## 🏗️ System Components

### Core Modules

```
┌─────────────────────────────────────────────────────────────┐
│          MULTI-DOCUMENT GRAPH RAG ARCHITECTURE              │
└─────────────────────────────────────────────────────────────┘

INPUT LAYER
───────────
  Raw .tex Files
  ├── TeXFiles/EquiJump/
  ├── TeXFiles/TransferableWavefunction/
  └── TeXFiles/...

PARSING & CHUNKING
──────────────────
  ┌──────────────────────┐
  │   LaTeXParser        │
  │  ┌────────────────┐  │
  │  │ Extract headers│  │  Detects: \section, \subsection, \label{}, \ref{}
  │  │ Hybrid chunking│  │  Creates: Chunks respecting sections + token limits
  │  │ Track refs     │  │
  │  └────────────────┘  │
  └─────────┬────────────┘
            │
            ▼
  LaTeXChunk objects
  ├── text
  ├── section_hierarchy
  ├── label_tags: [\label{} references]
  ├── ref_tags: [\ref{} references]
  └── token_count

GRAPH BUILDING
──────────────
  ┌──────────────────────┐
  │  GraphBuilder        │
  │  ┌────────────────┐  │
  │  │ Add chunks     │  │  Builds nodes from chunks
  │  │ Explicit refs  │  │  Creates edges:
  │  │ Hierarchy      │  │  - "ref": \ref{} → \label{}
  │  │ Semantic*      │  │  - "section_hierarchy": sequential chunks
  │  └────────────────┘  │  - "semantic": LLM relationships*
  └─────────┬────────────┘  (*optional, expensive)
            │
            ▼
  Graph
  ├── Nodes: GraphNode[]
  │   └── node_id, text, doc_id, section_hierarchy, labels, tokens
  └── Edges: GraphEdge[]
      ├── source_id, target_id, edge_type, weight, description
      └── Exported to: knowledge_graphs/*.json

VECTOR STORAGE
──────────────
  ┌─────────────────────────────┐
  │ MultiDocumentVectorDB       │
  │                             │
  │ One Chroma collection       │  scientific_rag_db/
  │ per document:               │  ├── doc_equijump/
  │                             │  │   └── chroma.sqlite3
  │  ┌─────────────────────┐   │  ├── doc_transfer_operators/
  │  │ doc_equijump        │   │  │   └── chroma.sqlite3
  │  │  ├── chunk_0001     │   │  └── ...
  │  │  ├── chunk_0002     │   │
  │  │  └── ...            │   │  Rich metadata per chunk:
  │  ├─ doc_transfer_ops   │   │  ├── section_hierarchy
  │  │  ├── chunk_0001     │   │  ├── outgoing_edges
  │  │  └── ...            │   │  ├── incoming_edges
  │  └─ ...                │   │  └── edge_types
  │                        │   │
  │ Embedding model:       │   │
  │ sentence-transformers/ │   │
  │ all-MiniLM-L12-v2     │   │
  └─────────────────────────────┘

QUERY ENGINE
────────────
  ┌──────────────────────────────┐
  │ MultiDocumentQueryEngine     │
  │                              │
  │ Methods:                     │
  │ ├─ query_single_document()   │  Per-document retrieval
  │ ├─ query_all_documents()     │  Multi-doc retrieval
  │ ├─ query_with_synthesis()    │  LLM synthesis
  │ ├─ find_bridges()            │  Cross-doc similarity
  │ └─ get_chunk_with_neighbors()│  Graph context
  │                              │
  │ Synthesis:                   │
  │ ├─ Aggregate results         │
  │ ├─ Feed to LLM               │
  │ └─ Return attributed answers │
  └──────────────────────────────┘

OUTPUT
──────
  Knowledge graphs/
  ├── complete_graph.json         ← All nodes + edges
  ├── graph_equijump.json         ← Per-document graphs
  ├── graph_transfer_operators.json
  └── collection_metadata.json    ← Chunk metadata index
  
  Query Results:
  ├── Retrieved chunks with similarity scores
  ├── Document attribution
  ├── Graph neighbors
  ├── Cross-document bridges
  └── LLM-synthesized answers
```

## 📊 Data Structures

### LaTeXChunk
```python
@dataclass
class LaTeXChunk:
    chunk_id: str                      # "doc_name_chunk_0001"
    text: str                          # Full chunk content
    section_hierarchy: List[str]       # ["1. Intro", "1.1 Motivation"]
    section_levels: List[SectionLevel] # [SECTION, SUBSECTION]
    ref_tags: List[str]                # ["eq:loss", "theorem:1"]
    label_tags: List[str]              # ["eq:loss_def", "th:1_proof"]
    token_count: int                   # ~450
    source_file: str                   # "equijump"
    byte_range: Tuple[int, int]        # (12345, 67890)
```

### GraphNode
```python
@dataclass
class GraphNode:
    node_id: str                       # chunk_id
    text: str                          # Full chunk text
    doc_id: str                        # "equijump"
    section_hierarchy: List[str]       # Hierarchical path
    label_tags: List[str]              # \label{} tags defined here
    token_count: int                   # Token count
```

### GraphEdge
```python
@dataclass
class GraphEdge:
    source_id: str                     # Source chunk
    target_id: str                     # Target chunk
    edge_type: str                     # "ref" | "section_hierarchy" | "semantic"
    weight: float                      # 1.0 (ref) | 0.8 (hierarchy) | 0.6 (semantic)
    description: str                   # Human-readable edge reason
```

### Vector DB Metadata (per chunk)
```json
{
    "doc_id": "equijump",
    "chunk_id": "equijump_chunk_0042",
    "section_hierarchy": "3. Experiments > 3.1 Setup",
    "section_count": 2,
    "token_count": 487,
    "has_labels": true,
    "label_tags": "exp:setup|ablation",
    "ref_tags": "algo:1|fig:2",
    "outgoing_edges": "equijump_chunk_0043|equijump_chunk_0047",
    "incoming_edges": "equijump_chunk_0041",
    "edge_types": "ref|section_hierarchy"
}
```

## 🔄 Processing Pipeline

### Phase 1: Parse

```
Input: ./TeXFiles/EquiJump/*.tex
  ↓
LaTeXParser.parse_folder()
  ├─ Detect section headers
  ├─ Extract \label{} and \ref{} tags
  ├─ Split by paragraph + token limits
  └─ Create LaTeXChunk objects
  ↓
Output: Dict[doc_id, List[LaTeXChunk]]
```

### Phase 2: Build Graph

```
Input: Chunks with labels/refs
  ↓
GraphBuilder.build_graph()
  ├─ Add chunks as nodes
  ├─ Find explicit refs (where \ref{X} → \label{X})
  ├─ Link sequential chunks (hierarchy)
  ├─ Optional: LLM semantic edges
  └─ Export to JSON
  ↓
Output: Dict[node_id, GraphNode], List[GraphEdge]
```

### Phase 3: Ingest to Vector DB

```
Input: Chunks + Graph
  ↓
MultiDocumentVectorDB.ingest_document()
  ├─ Create per-doc Chroma collection
  ├─ Embed chunks with SentenceTransformer
  ├─ Store rich metadata (includes edge info)
  └─ Index for similarity search
  ↓
Output: scientific_rag_db/doc_{doc_id}/chroma.sqlite3
```

### Phase 4: Query

```
User Query: "Compare methodologies"
  ↓
MultiDocumentQueryEngine.query_with_synthesis()
  ├─ Retrieve top-K chunks per document
  ├─ Aggregate results
  ├─ Build context for LLM
  ├─ Call LLM for synthesis
  └─ Return with attribution
  ↓
Output: Synthesized answer with source references
```

## 🔗 Edge Types & Weights

| Type | Created By | Weight | Use Case |
|------|-----------|--------|----------|
| `ref` | `\ref{}` → `\label{}` matching | 1.0 | Explicit cross-references |
| `section_hierarchy` | Sequential chunks in same section | 0.8 | Natural document flow |
| `semantic` | LLM analysis (optional) | 0.6 | Conceptual relationships |

### Weight Impact
- **Re-ranking**: Higher weight = more central node = ranked higher
- **Bridge scoring**: Connections through high-weight edges are "stronger"
- **Context expansion**: Following high-weight edges first

## 🎯 Query Flows

### Single-Document Query
```
Query: "What is the methodology?"
  ↓
Engine.query_single_document(doc_id="equijump")
  ├─ Embed query
  ├─ Search: equijump's Chroma collection
  ├─ Retrieve: top-5 similar chunks
  └─ Return: [{"chunk_id", "text", "similarity", "metadata"}]
```

### Multi-Document Query
```
Query: "Compare approaches across papers"
  ↓
Engine.query_all_documents()
  ├─ For each doc:
  │  ├─ Embed query
  │  ├─ Search: doc's Chroma collection
  │  └─ Retrieve: top-3 per doc
  ├─ Aggregate results
  ├─ Score docs by avg similarity
  └─ Return: {doc_id → results}
```

### Cross-Document Synthesis
```
Query: "Compare methodologies"
  ↓
Engine.query_with_synthesis()
  ├─ Multi-doc retrieval
  ├─ Build context: "Doc A says X... Doc B says Y..."
  ├─ Call LLM: "Given these results, synthesize..."
  └─ Return: Synthesized answer with attribution
```

### Bridge Finding
```
Query: "Find connections between doc1 and doc2"
  ↓
Engine.find_bridges_between_documents()
  ├─ For each chunk in doc1:
  │  ├─ Use as query for doc2's collection
  │  └─ Get similarity scores
  ├─ Filter: similarity > threshold
  ├─ Extract: shared concepts (LLM)
  └─ Return: [(chunk1, chunk2, similarity, concepts)]
```

## 💾 Database Schema

### Per-Document Chroma Collection
```
Collection: doc_{doc_id}_chunks

IDs:
  chunk_id (e.g., "equijump_chunk_0042")

Documents:
  Full chunk text (~450 tokens)

Metadatas:
  {
    "doc_id": "equijump",
    "chunk_id": "equijump_chunk_0042",
    "section_hierarchy": "3. Experiments",
    "section_count": 2,
    "token_count": 487,
    "label_tags": "exp:setup|ablation",
    "ref_tags": "algo:1|fig:2",
    "outgoing_edges": "equijump_chunk_0043",
    "incoming_edges": "equijump_chunk_0041",
    "edge_types": "ref|section_hierarchy"
  }

Embeddings:
  384-dimensional vectors (SentenceTransformer)
```

## 🚀 Performance Characteristics

### Parsing
- **Time**: O(n) where n = document size
- **Space**: O(m) where m = number of chunks
- **Example**: 50-page paper → ~100-150 chunks → ~5 seconds

### Graph Building
- **Explicit edges**: O(r) where r = number of refs (fast)
- **Hierarchy edges**: O(c) where c = number of chunks (fast)
- **Semantic edges**: O(c²) → O(k·c) with max_edges_per_chunk (expensive!)

### Querying
- **Single doc**: O(log n) vector search + metadata lookup
- **Multi-doc**: O(k · log n_i) for k documents
- **Synthesis**: Latency depends on LLM

## 📈 Scalability Notes

| Component | Scalability | Bottleneck |
|-----------|-------------|-----------|
| Parsing | Linear O(n) | File I/O, LaTeX regex |
| Graph building | Quadratic O(c²) for semantic | LLM calls per pair |
| Vector storage | Per-collection indexing | Chroma HNSW index |
| Querying | Vector search efficiency | Embedding model latency |
| Synthesis | LLM throughput | Rate limits, API costs |

---
