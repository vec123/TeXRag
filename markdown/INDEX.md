"""
INDEX - Multi-Document Graph RAG System
Complete file manifest and quick reference
"""

# ============================================================================
# CORE SYSTEM MODULES (New)
# ============================================================================

"""
src/tex_parser.py (380 lines)
─────────────────
Main LaTeX parsing and chunking engine.

Classes:
  - LaTeXParser: Main parsing class
    Methods:
      parse_tex_file(path, doc_id) → List[LaTeXChunk]
      parse_folder(folder, recursive=True) → Dict[doc_id, List[LaTeXChunk]]
      
  - LaTeXChunk: Dataclass representing a parsed chunk
  - SectionLevel: Enum for LaTeX hierarchy levels

Key Features:
  ✓ Intelligent hybrid chunking (section-aware + token limits)
  ✓ Extracts \label{} and \ref{} tags
  ✓ Builds section hierarchy
  ✓ Estimates tokens approximately
  ✓ Preserves byte ranges for source mapping
  ✓ Handles comments (% lines)
  ✓ Recursive folder processing

Usage:
  parser = LaTeXParser(max_tokens=1000)
  chunks = parser.parse_tex_file("./paper.tex", "paper_id")
  # or
  all_chunks = parser.parse_folder("./TeXFiles/")
"""

"""
src/graph_builder.py (410 lines)
────────────────────
Knowledge graph construction with multiple edge types.

Classes:
  - GraphBuilder: Main graph building class
    Methods:
      add_chunks(chunks, doc_id) → None
      build_graph(all_chunks, build_semantic) → (nodes, edges)
      build_explicit_ref_edges(chunks) → List[GraphEdge]
      build_hierarchical_edges(chunks) → List[GraphEdge]
      build_semantic_edges(chunks) → List[GraphEdge]
      export_to_json(output_path) → None
      get_neighbors(node_id, edge_type) → List[str]
      
  - GraphNode: Dataclass for graph nodes
  - GraphEdge: Dataclass for graph edges

Edge Types:
  - "ref": Explicit \ref{} → \label{} references (weight: 1.0)
  - "section_hierarchy": Sequential chunks in same section (weight: 0.8)
  - "semantic": LLM-detected relationships (weight: 0.6)

Usage:
  builder = GraphBuilder(use_semantic_edges=False)
  nodes, edges = builder.build_graph(chunks_dict)
  builder.export_to_json("./graph.json")
"""

"""
src/multi_doc_embedder.py (410 lines)
──────────────────────────
Per-document vector database management with Chroma.

Classes:
  - MultiDocumentVectorDB: Main vector DB management class
    Methods:
      ingest_document(doc_id, chunks, graph_nodes, graph_edges) → None
      query_document(doc_id, query_text, n_results) → List[Dict]
      query_multiple_documents(doc_ids, query_text, n_results_per_doc) → Dict
      get_collection_stats(doc_id) → Dict
      get_all_documents() → Dict[doc_id, Dict]
      export_metadata(output_path) → None
      get_chunk_with_context(doc_id, chunk_id, include_neighbors) → Dict

Features:
  ✓ One Chroma collection per document
  ✓ Rich metadata storage (sections, labels, refs, edges)
  ✓ Semantic similarity search
  ✓ Graph information in metadata
  ✓ Multi-document batch queries
  ✓ Metadata export for analysis

Usage:
  vector_db = MultiDocumentVectorDB(db_root_path="./scientific_rag_db")
  vector_db.ingest_document("equijump", chunks, nodes, edges)
  results = vector_db.query_document("equijump", "Your question", n_results=5)
"""

"""
src/multi_doc_query_engine.py (380 lines)
───────────────────────────────
Advanced query capabilities: synthesis, bridges, context.

Classes:
  - MultiDocumentQueryEngine: Query engine with LLM synthesis
    Methods:
      query_single_document(doc_id, query_text, n_results, use_graph_reranking) → Dict
      query_all_documents(query_text, n_results_per_doc, top_k_docs) → Dict
      find_bridges_between_documents(doc_id_1, doc_id_2, similarity_threshold) → Dict
      query_with_synthesis(query_text, doc_ids, n_results_per_doc) → Dict
      get_chunk_with_neighbors(doc_id, chunk_id) → Dict

Query Types:
  1. Single-doc retrieval
  2. Multi-doc retrieval
  3. Cross-document synthesis with LLM
  4. Bridge detection between papers
  5. Graph-aware context (chunks with neighbors)

Usage:
  engine = MultiDocumentQueryEngine(vector_db, graph_builder)
  results = engine.query_with_synthesis("Compare approaches")
  bridges = engine.find_bridges_between_documents("doc1", "doc2")
"""

# ============================================================================
# ORCHESTRATION & ENTRY POINTS (New)
# ============================================================================

"""
build_multi_doc_graph.py (160 lines)
──────────────────────────
Main pipeline orchestration: Parse → Build Graph → Ingest → Export

Main Function:
  build_multi_document_graph(
      input_folder: str,
      output_graph_path: str = "./knowledge_graphs",
      db_root_path: str = "./scientific_rag_db",
      config: Dict = None,
      build_semantic_edges: bool = False
  ) → (MultiDocumentVectorDB, Dict[chunks], GraphBuilder)

4-Phase Pipeline:
  Phase 1: Parse all .tex files with hybrid chunking
  Phase 2: Build knowledge graph with \ref{} anchors
  Phase 3: Ingest into per-document vector collections
  Phase 4: Export graphs and metadata

Usage:
  python build_multi_doc_graph.py
  # or in code:
  from build_multi_doc_graph import build_multi_document_graph
  vector_db, chunks, graph = build_multi_document_graph(
      input_folder="./TeXFiles"
  )
"""

"""
quickstart_rag.py (270 lines)
──────────────────
Quick start script - ready-to-run demonstration.

Features:
  ✓ Builds graph from ./TeXFiles
  ✓ Shows graph statistics
  ✓ Demonstrates 5 query types
  ✓ Shows bridge detection
  ✓ Displays synthesis results
  ✓ Formatted output with examples

Usage:
  python quickstart_rag.py
  # Automatically:
  #   1. Parses .tex files
  #   2. Builds graph
  #   3. Ingests into vector DB
  #   4. Runs demo queries
  #   5. Shows results
"""

"""
demo_multi_doc_rag.py (240 lines)
─────────────────────
Comprehensive demo with multiple query examples.

Examples Included:
  1. Single-document queries
  2. Multi-document queries
  3. Cross-document synthesis
  4. Bridge detection
  5. Graph context retrieval

Usage:
  python demo_multi_doc_rag.py
  # Shows all query capabilities with sample output
"""

# ============================================================================
# DOCUMENTATION (New)
# ============================================================================

"""
GRAPH_RAG_README.md (280 lines)
───────────────────
User-facing guide for the system.

Contents:
  ✓ Overview and features
  ✓ Architecture overview (visual diagrams)
  ✓ Quick start guide (3 steps)
  ✓ Configuration reference
  ✓ Graph structure documentation
  ✓ Use cases (4 examples)
  ✓ Vector database details
  ✓ Troubleshooting guide
  ✓ Future enhancements

Audience: Users wanting to understand and use the system
"""

"""
ARCHITECTURE.md (400 lines)
──────────────
Technical architecture and implementation details.

Contents:
  ✓ System component diagram
  ✓ Data structure definitions
  ✓ Processing pipeline (4 phases)
  ✓ Edge types and weights
  ✓ 6 types of query flows with diagrams
  ✓ Database schema and metadata
  ✓ Performance characteristics
  ✓ Scalability analysis

Audience: Developers wanting to understand internals
"""

"""
MIGRATION_GUIDE.md (320 lines)
──────────────────
Integration with existing code and migration path.

Contents:
  ✓ What changed from old system
  ✓ 3 migration strategies
  ✓ API comparison (old vs new)
  ✓ Configuration guidance
  ✓ Integration examples (3)
  ✓ Troubleshooting
  ✓ File structure after migration
  ✓ Recommended phased approach

Audience: Teams integrating with existing systems
"""

"""
IMPLEMENTATION_SUMMARY.md (400 lines)
──────────────────────
High-level overview of what was built.

Contents:
  ✓ What was built (5 items)
  ✓ Design decisions made
  ✓ Files created (with line counts)
  ✓ Key features (6 categories)
  ✓ Getting started (3 steps)
  ✓ Output structure
  ✓ Backward compatibility
  ✓ What this enables (3 workflows)
  ✓ Technical stack
  ✓ Performance metrics
  ✓ Next steps

Audience: Project overview and navigation
"""

"""
INDEX.md (This file)
─────────
Quick reference manifest of all new files.

Contents:
  ✓ Core system modules
  ✓ Orchestration & entry points
  ✓ Documentation
  ✓ Configuration updates
  ✓ File organization tips
  ✓ Quick reference table
"""

# ============================================================================
# CONFIGURATION (Updated)
# ============================================================================

"""
conf/conf.py (Updated)
──────────
Added new configuration parameters for hybrid chunking and graph building.

New Settings:
  "max_tokens_per_chunk": 1000           # Target chunk size
  "tokens_per_word": 1.3                 # Token estimation
  "build_semantic_edges": False          # LLM edge detection
  "max_edges_per_chunk": 3               # For semantic edges
  
Also Added:
  "db_root_path": "./scientific_rag_db"  # Per-doc DB location

Backward Compatible:
  ✓ Old settings still present
  ✓ Both systems can coexist
  ✓ No breaking changes
"""

# ============================================================================
# QUICK REFERENCE
# ============================================================================

"""
KEY CLASSES TO REMEMBER
═══════════════════════

LaTeXParser
  → Parses raw .tex files
  → Methods: parse_tex_file(), parse_folder()
  
LaTeXChunk
  → Represents a parsed chunk
  → Contains: text, section_hierarchy, labels, refs, tokens
  
GraphBuilder
  → Builds knowledge graph
  → Methods: build_graph(), export_to_json()
  
GraphNode, GraphEdge
  → Graph components
  
MultiDocumentVectorDB
  → Manages per-document Chroma collections
  → Methods: ingest_document(), query_document(), query_multiple_documents()
  
MultiDocumentQueryEngine
  → High-level queries with synthesis
  → Methods: query_with_synthesis(), find_bridges_between_documents()


TYPICAL WORKFLOW
════════════════

Step 1: Import
  from build_multi_doc_graph import build_multi_document_graph
  
Step 2: Build graph
  vector_db, chunks, graph = build_multi_document_graph(
      input_folder="./TeXFiles"
  )
  
Step 3: Create query engine
  from src.multi_doc_query_engine import MultiDocumentQueryEngine
  engine = MultiDocumentQueryEngine(vector_db, graph)
  
Step 4: Query
  result = engine.query_with_synthesis("Your question")
  
Step 5: Use results
  print(result["synthesis"])
  print(result["retrieved_results"])


OUTPUT LOCATIONS
════════════════

Graphs:        ./knowledge_graphs/
  ├── complete_graph.json
  ├── graph_*.json
  └── collection_metadata.json

Vector DBs:    ./scientific_rag_db/
  ├── doc_*/
  │  └── chroma.sqlite3
  └── ...


DOCUMENTATION READING ORDER
═══════════════════════════

1. IMPLEMENTATION_SUMMARY.md  ← Start here for overview
2. GRAPH_RAG_README.md        ← Learn how to use it
3. ARCHITECTURE.md            ← Understand internals
4. MIGRATION_GUIDE.md         ← Integrate with existing code
5. QUICK_REFERENCE.md         ← This file for navigation


COMMON TASKS
════════════

Task: Build graph from .tex files
  $ python quickstart_rag.py

Task: Run full pipeline
  >> from build_multi_doc_graph import build_multi_document_graph
  >> db, chunks, graph = build_multi_document_graph("./TeXFiles")

Task: Query all documents
  >> engine.query_all_documents("What is the methodology?")

Task: Find bridges between papers
  >> engine.find_bridges_between_documents("doc1", "doc2")

Task: Cross-document synthesis
  >> engine.query_with_synthesis("Compare approaches")

Task: Get graph statistics
  >> print(f"Nodes: {len(graph.nodes)}, Edges: {len(graph.edges)}")

Task: Export graph for analysis
  >> graph.export_to_json("./my_graph.json")
"""

# ============================================================================
# FILE STATISTICS
# ============================================================================

"""
CODE FILES CREATED:  6 files, ~2,000 lines of code
  - 4 core system modules
  - 2 orchestration/entry points

DOCUMENTATION:       4 comprehensive guides
  - ~1,400 lines of documentation
  - Multiple use cases and examples

CONFIGURATION:       1 file updated
  - Added 4 new settings
  - Backward compatible

TOTAL NEW CODE:      ~3,400 lines (code + docs + examples)
"""

# ============================================================================
# NEXT STEPS
# ============================================================================

"""
To Get Started:

1. Read IMPLEMENTATION_SUMMARY.md (high-level overview)

2. Run quickstart_rag.py:
   $ cd ~/ScientificRAG
   $ python quickstart_rag.py

3. Explore the generated files:
   - ./knowledge_graphs/ (JSON exports)
   - ./scientific_rag_db/ (Chroma collections)

4. Try building your own queries:
   - Open demo_multi_doc_rag.py
   - Modify the queries
   - Run and see results

5. Integrate into your app:
   - Import MultiDocumentQueryEngine
   - Use query methods
   - Build UI on top

Questions? See GRAPH_RAG_README.md for troubleshooting
"""
