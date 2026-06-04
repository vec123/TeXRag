"""
Multi-Document Graph RAG Pipeline

Orchestrates the complete pipeline:
1. Parse raw .tex files with hybrid chunking
2. Build knowledge graph with explicit anchors (\ref{} tags)
3. Ingest into per-document vector collections
4. Export graph for analysis
"""

import os, json
from dotenv import load_dotenv
from typing import Dict, List, Tuple
from conf import conf
from src.parsing.tex_parser import LaTeXParser
from src.graph.graph_builder import GraphBuilder
from src.storage.embedder import MultiDocumentVectorDB

from conf.conf import SYSTEM_CONFIG

from src.agents.agent_core import init_model
from src.agents.agent_core import init_model

load_dotenv()
def build_multi_document_graph(
    input_folder: str,
    output_graph_path: str = "./knowledge_graphs",
    db_root_path: str = "./scientific_rag_db",
    config: Dict = None,
    build_semantic_edges: bool = False
) -> Tuple[MultiDocumentVectorDB, Dict, List]:
    """
    Complete pipeline: Parse → Build Graph → Ingest.
    
    Args:
        input_folder: Folder containing .tex files
        output_graph_path: Directory to save graph JSONs
        db_root_path: Root directory for vector databases
        config: System configuration
        build_semantic_edges: If True, use LLM to find semantic relationships (expensive)
        
    Returns:
        (MultiDocumentVectorDB instance, all_chunks dict, graph_builder)
    """
    config = config or SYSTEM_CONFIG
    
    # Initialize LLM if using semantic edges
    if build_semantic_edges:
        
        init_model(config)
    
    os.makedirs(output_graph_path, exist_ok=True)
    
    print("=" * 80)
    print("🚀 MULTI-DOCUMENT GRAPH RAG PIPELINE")
    print("=" * 80)
    
    # ========================================================================
    # STEP 1: PARSE ALL .TEX FILES WITH HYBRID CHUNKING
    # ========================================================================
    print("\n📖 STEP 1: Parsing LaTeX files with hybrid chunking...\n")
    
    parser = LaTeXParser(
        max_tokens=config.get("max_tokens_per_chunk", 1000),
        tokens_per_word=1.3
    )
    
    all_chunks = parser.parse_folder(input_folder, recursive=True)
    
    if not all_chunks:
        print("❌ No .tex files found or parsing failed!")
        return None, {}, None
    
    print(f"\n✅ Parsing complete:")
    for doc_id, chunks in all_chunks.items():
        print(f"   {doc_id}: {len(chunks)} chunks")
    
    # ========================================================================
    # STEP 2: BUILD KNOWLEDGE GRAPH WITH \ref{} ANCHORS
    # ========================================================================
    print("\n" + "=" * 80)
    print("🔗 STEP 2: Building knowledge graph with explicit anchors...\n")
    
    graph_builder = GraphBuilder(use_semantic_edges=build_semantic_edges, verbose=True)
    nodes, edges = graph_builder.build_graph(all_chunks, build_semantic=build_semantic_edges)
    
    print(f"\n✅ Graph built:")
    print(f"   Nodes: {len(nodes)}")
    print(f"   Edges: {len(edges)}")
    
    # Analyze edge types
    edge_types = {}
    for edge in edges:
        edge_types[edge.edge_type] = edge_types.get(edge.edge_type, 0) + 1
    
    for edge_type, count in edge_types.items():
        print(f"   - {edge_type}: {count}")
    
    # ========================================================================
    # STEP 3: INGEST INTO PER-DOCUMENT VECTOR COLLECTIONS
    # ========================================================================
    print("\n" + "=" * 80)
    print("💾 STEP 3: Ingesting into per-document vector collections...\n")
    
    vector_db = MultiDocumentVectorDB(
        db_root_path=db_root_path,
        embedding_model=config.get("embedding_model", "sentence-transformers/all-MiniLM-L12-v2")
    )
    
    # For each document, filter its chunks and edges
    for doc_id, doc_chunks in all_chunks.items():
        # 1. Filter chunks to keep only unique instances by chunk_id
        seen_ids = set()
        unique_chunks = []
        for chunk in doc_chunks:
            if chunk.chunk_id not in seen_ids:
                unique_chunks.append(chunk)
                seen_ids.add(chunk.chunk_id)
                
        # 2. Use unique_chunks instead of doc_chunks
        doc_chunk_ids = {chunk.chunk_id for chunk in unique_chunks}
        doc_nodes = {nid: node for nid, node in nodes.items() if node.doc_id == doc_id}
        doc_edges = [edge for edge in edges 
                    if edge.source_id in doc_chunk_ids or edge.target_id in doc_chunk_ids]
        
        # 3. Ingest
        vector_db.ingest_document(doc_id, unique_chunks, doc_nodes, doc_edges)
    
    print(f"\n✅ Vector database initialized:")
    docs_info = vector_db.get_all_documents()
    for doc_id, info in docs_info.items():
        print(f"   {doc_id}: {info['chunk_count']} chunks")
    
    # ========================================================================
    # STEP 4: EXPORT GRAPH AND METADATA
    # ========================================================================
    print("\n" + "=" * 80)
    print("📤 STEP 4: Exporting graph and metadata...\n")
    
    # Export full graph
    graph_json_path = os.path.join(output_graph_path, "complete_graph.json")
    graph_builder.export_to_json(graph_json_path)
    
    # Export per-document graphs
    for doc_id, doc_chunks in all_chunks.items():
        doc_chunk_ids = {chunk.chunk_id for chunk in doc_chunks}
        doc_nodes = {nid: node for nid, node in nodes.items() if node.doc_id == doc_id}
        doc_edges = [edge for edge in edges 
                    if edge.source_id in doc_chunk_ids or edge.target_id in doc_chunk_ids]
        
        import json
        from dataclasses import asdict
        
        doc_graph = {
            "doc_id": doc_id,
            "nodes": [asdict(node) for node in doc_nodes.values()],
            "edges": [asdict(edge) for edge in doc_edges],
            "stats": {
                "num_nodes": len(doc_nodes),
                "num_edges": len(doc_edges),
            }
        }
        
        doc_graph_path = os.path.join(output_graph_path, f"graph_{doc_id}.json")
        with open(doc_graph_path, 'w', encoding='utf-8') as f:
            json.dump(doc_graph, f, indent=2, ensure_ascii=False)
    
    # Export metadata
    metadata_path = os.path.join(output_graph_path, "collection_metadata.json")
    vector_db.export_metadata(metadata_path)
    
    print(f"\n✅ Exports complete:")
    print(f"   Graph: {graph_json_path}")
    print(f"   Per-doc graphs: {output_graph_path}/graph_*.json")
    print(f"   Metadata: {metadata_path}")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print("\n" + "=" * 80)
    print("✨ PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\n📊 Summary:")
    print(f"   Total documents: {len(all_chunks)}")
    print(f"   Total chunks: {len(nodes)}")
    print(f"   Total edges: {len(edges)}")
    print(f"   Vector DB root: {db_root_path}")
    print(f"   Graph exports: {output_graph_path}")
    
    return vector_db, all_chunks, graph_builder


if __name__ == "__main__":
    # Example usage
    input_folder = SYSTEM_CONFIG.get("input_folder", "./TeXFiles/TransferableWavefunction")
    output_graph_path = SYSTEM_CONFIG.get("output_graph_path", "./knowledge_graphs")
    db_root_path = SYSTEM_CONFIG.get("db_root_path", "./scientific_rag_db")
    SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY", None)
    SYSTEM_CONFIG["model_provider"] = os.getenv("MODEL_PROVIDER", None)
    
    vector_db, chunks, graph = build_multi_document_graph(
        input_folder=input_folder,
        output_graph_path=output_graph_path,
        db_root_path=db_root_path,
        config=SYSTEM_CONFIG,
        build_semantic_edges=True,  # Set to True for expensive LLM-based edge detection
    )
