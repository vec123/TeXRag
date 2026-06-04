# Integration & Migration Guide

This document explains how to integrate the new multi-document graph RAG system with your existing codebase.

## 🎯 What Changed

### Before: Pre-Structured Node System
```
LaTeX files with \begin{formulanode}...\end{formulanode}
         ↓
    Fixed node boundaries
         ↓
    Processed with NodeDispatcher agents
         ↓
    Single vector collection
```

### After: Raw .tex + Graph System  
```
Raw .tex files (any structure)
         ↓
    LaTeXParser (hybrid chunking)
         ↓
    GraphBuilder (with \ref{} anchors)
         ↓
    Per-document Chroma collections
         ↓
    MultiDocumentQueryEngine (with synthesis)
```

---

## 📝 How to Use

### Option 1: Start Fresh with New System (Recommended)

```python
from build_multi_doc_graph import build_multi_document_graph
from src.multi_doc_query_engine import MultiDocumentQueryEngine

# Build graph from your raw .tex files
vector_db, chunks, graph = build_multi_document_graph(
    input_folder="./TeXFiles",
    output_graph_path="./knowledge_graphs",
    db_root_path="./scientific_rag_db"
)

# Use the query engine
query_engine = MultiDocumentQueryEngine(vector_db, graph)

# Query across all documents
results = query_engine.query_all_documents("Your question here")
```

### Option 2: Migrate from Old System Gradually

**Old code still works:**
```python
# Old orchestrate_embedding.py code still functions
from src.orchestrate_embedding import process_input_folder
from conf.conf import SYSTEM_CONFIG

# This still works for pre-structured formulanodes
process_input_folder(SYSTEM_CONFIG)
```

**New code works alongside:**
```python
# New system uses different database path
vector_db = MultiDocumentVectorDB(db_root_path="./scientific_rag_db")

# Old system uses SYSTEM_CONFIG["db_path"]
# So they don't conflict
```

### Option 3: Convert Old Data

If you already have processed chunks in the old system:

```python
from src.orchestrate_embedding import extract_node_contents
from src.multi_doc_embedder import MultiDocumentVectorDB
from src.graph_builder import GraphBuilder

# Fetch old chunks
old_chunks = get_all_nodes("./latex_vector_db")

# Create new chunks
tex_chunks = [LaTeXChunk(...) for chunk in old_chunks]

# Ingest into new system
vector_db = MultiDocumentVectorDB()
vector_db.ingest_document("doc_name", tex_chunks)
```

---

## 🔄 API Comparison

### Old: Query Single Collection
```python
from src.embedder import get_collection

collection = get_collection()
results = collection.query(query_texts=[query], n_results=5)
```

### New: Query Multiple Documents
```python
from src.multi_doc_embedder import MultiDocumentVectorDB

vector_db = MultiDocumentVectorDB()
results = vector_db.query_all_documents(
    doc_ids=["doc1", "doc2"],
    query_text=query,
    n_results_per_doc=5
)
```

### Old: Build Relations (expensive)
```python
from src.TeX_agents import RelationAgent

agent = RelationAgent()
# Pairwise LLM calls for every pair of chunks (O(n²))
```

### New: Use Graph Directly
```python
from src.graph_builder import GraphBuilder

neighbors = graph_builder.get_neighbors(chunk_id)
# Direct graph lookup (O(1))
```

---

## 📦 Configuration

### Using Both Systems

In `conf/conf.py`:

```python
SYSTEM_CONFIG = {
    # For OLD system (still works)
    "db_path": "./latex_vector_db",
    "collection_name": "latex_rag_nodes",
    
    # For NEW system
    "db_root_path": "./scientific_rag_db",
    
    # Shared settings
    "embedding_model": "sentence-transformers/all-MiniLM-L12-v2",
    "model_name": "gemini-2.5-flash",
    "model_provider": "google",
}
```

### Database Isolation
- **Old system**: `./latex_vector_db/` (unchanged)
- **New system**: `./scientific_rag_db/` (per-document sub-folders)
- **No conflicts**: Both can run simultaneously

---

## 🔄 Data Flow Examples

### Example 1: Process Raw .tex → Query

```python
# 1. Parse and build
from build_multi_doc_graph import build_multi_document_graph

vector_db, _, graph = build_multi_document_graph(
    input_folder="./TeXFiles"
)

# 2. Query
from src.multi_doc_query_engine import MultiDocumentQueryEngine

engine = MultiDocumentQueryEngine(vector_db, graph)
answer = engine.query_with_synthesis(
    query_text="Compare approaches",
    doc_ids=["equijump", "transfer_operators"]
)
```

### Example 2: Add New Document to Existing DB

```python
from src.tex_parser import LaTeXParser
from src.graph_builder import GraphBuilder
from src.multi_doc_embedder import MultiDocumentVectorDB

# Parse new .tex file
parser = LaTeXParser()
chunks = parser.parse_tex_file("./path/to/new_paper.tex", "new_paper")

# Build local graph for this doc
builder = GraphBuilder()
builder.add_chunks(chunks, "new_paper")

# Ingest into existing DB
vector_db = MultiDocumentVectorDB(db_root_path="./scientific_rag_db")
vector_db.ingest_document("new_paper", chunks)
```

### Example 3: Combine with Streamlit App

```python
import streamlit as st
from src.multi_doc_query_engine import MultiDocumentQueryEngine

# In your streamlit_app.py
@st.cache_resource
def load_rag_system():
    from build_multi_doc_graph import build_multi_document_graph
    from conf.conf import SYSTEM_CONFIG
    
    vector_db, _, graph = build_multi_document_graph(
        input_folder="./TeXFiles",
        config=SYSTEM_CONFIG
    )
    return MultiDocumentQueryEngine(vector_db, graph)

engine = load_rag_system()

# User interface
query = st.text_input("Ask a question about the papers:")
if query:
    result = engine.query_with_synthesis(
        query_text=query,
        doc_ids=None  # All documents
    )
    st.write(result["synthesis"])
    
    # Show sources
    st.subheader("Sources:")
    for doc_id, results in result["retrieved_results"].items():
        for r in results:
            st.caption(f"{doc_id}: {r['text'][:100]}...")
```

---

## ⚙️ Troubleshooting

### Issue: "No such file or directory: ./scientific_rag_db"
**Solution**: First run `build_multi_document_graph()` to create the database:
```python
from build_multi_doc_graph import build_multi_document_graph
vector_db, _, _ = build_multi_document_graph(input_folder="./TeXFiles")
```

### Issue: "Collection not found"
**Check**:
1. Document was actually ingested: `vector_db.get_all_documents()`
2. Using correct doc_id (matches folder/file structure)
3. Vector DB path is correct: `./scientific_rag_db/`

### Issue: Queries return empty results
**Try**:
1. Reduce `similarity_threshold` in bridge detection
2. Check if chunks were actually created: `list(vector_db.collections.keys())`
3. Increase `n_results_per_doc`
4. Use different query (too specific queries may return nothing)

### Issue: Slow inference
**Optimize**:
1. Disable semantic edges: `build_semantic_edges=False`
2. Use smaller embedding model
3. Increase `max_tokens_per_chunk` to create fewer chunks
4. Use a cheaper/faster LLM for synthesis

---

## 🗂️ File Structure After Migration

```
ScientificRAG/
├── src/
│   ├── tex_parser.py              [NEW] Raw LaTeX parsing
│   ├── graph_builder.py           [NEW] Graph construction
│   ├── multi_doc_embedder.py      [NEW] Per-doc vector DB
│   ├── multi_doc_query_engine.py  [NEW] Query + synthesis
│   ├── orchestrate_embedding.py   [OLD] Still works
│   ├── TeX_agents.py              [OLD] Still works
│   ├── embedder.py                [OLD] Still works
│   └── agent_core.py              [OLD] Still works
├── build_multi_doc_graph.py       [NEW] Full pipeline
├── demo_multi_doc_rag.py          [NEW] Examples
├── quickstart_rag.py              [NEW] Quick start
├── GRAPH_RAG_README.md            [NEW] Full docs
├── MIGRATION_GUIDE.md             [NEW] This file
├── knowledge_graphs/              [NEW] Graph exports
├── scientific_rag_db/             [NEW] Per-doc vector DBs
├── latex_vector_db/               [OLD] Legacy system (untouched)
└── TeXFiles/                      [YOUR DATA]
```

---

## 🚀 Recommended Approach

1. **Week 1-2**: Run new system in parallel with old
   - Keep old `build_graph.py` workflows running
   - Test new `build_multi_doc_graph.py` on sample data
   - Verify results match expectations

2. **Week 3-4**: Integrate into applications
   - Update query interfaces to use `MultiDocumentQueryEngine`
   - Add cross-document synthesis to Streamlit app
   - Build bridge detection UI

3. **Week 5+**: Full migration (optional)
   - Delete old `.formulanode` preprocessing
   - Archive `orchestrate_embedding.py`
   - Use only new system for new documents

---

## 📚 Quick Reference

| Task | Command |
|------|---------|
| Build graph from raw .tex | `python build_multi_doc_graph.py` |
| Run demo | `python demo_multi_doc_rag.py` |
| Quick start | `python quickstart_rag.py` |
| Use in Python | `from build_multi_doc_graph import ...` |
| Query documents | `engine.query_all_documents(query)` |
| Find bridges | `engine.find_bridges_between_documents(doc1, doc2)` |
| Synthesize results | `engine.query_with_synthesis(query)` |

---
