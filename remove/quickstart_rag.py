#!/usr/bin/env python3
"""
Quick Start: Build and Query Your Graph RAG

This script demonstrates the complete workflow on your existing TeXFiles.
Run this to test the system with EquiJump and TransferableWavefunction papers.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.unstructured_tex.build_multi_doc_graph import build_multi_document_graph
from src.query.multi_doc_query_engine import MultiDocumentQueryEngine
from conf.conf import SYSTEM_CONFIG

SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY")
def main():
    """Complete workflow demonstration."""
    
    print("\n" + "=" * 80)
    print("🚀 SCIENTIFIC RAG - MULTI-DOCUMENT GRAPH BUILDER")
    print("=" * 80)
    
    # Step 1: Initialize
    print("\n⚙️  Initializing system...")
    print(f"   Input folder: ./TeXFiles")
    print(f"   Output graphs: ./knowledge_graphs")
    print(f"   Vector DB: ./scientific_rag_db")
    print(f"   Embedding model: {SYSTEM_CONFIG['embedding_model']}")
    
    # Step 2: Build graph
    print("\n📖 Building knowledge graph from raw .tex files...")
    print("   (This may take a minute for larger documents)")
    
    try:
        vector_db, all_chunks, graph_builder = build_multi_document_graph(
            input_folder="./TeXFiles/TransferableWavefunction",  # Change to "./TeXFiles" to process all
            output_graph_path="./knowledge_graphs",
            db_root_path="./scientific_rag_db",
            config=SYSTEM_CONFIG,
            build_semantic_edges=False,  # Disable for speed; enable for thoroughness
        )
        
        if not vector_db:
            print("\n❌ Failed to build graph. Check your .tex files.")
            return
        
    except Exception as e:
        print(f"\n❌ Error during graph building: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Step 3: Show graph statistics
    print("\n" + "-" * 80)
    print("📊 GRAPH STATISTICS")
    print("-" * 80)
    
    if graph_builder:
        print(f"\nTotal nodes: {len(graph_builder.nodes)}")
        print(f"Total edges: {len(graph_builder.edges)}")
        
        edge_counts = {}
        for edge in graph_builder.edges:
            edge_counts[edge.edge_type] = edge_counts.get(edge.edge_type, 0) + 1
        
        print("\nEdge types:")
        for etype, count in sorted(edge_counts.items()):
            print(f"  - {etype:20s}: {count:4d}")
    
    print("\nDocuments indexed:")
    for doc_id, info in vector_db.get_all_documents().items():
        print(f"  - {doc_id:30s}: {info['chunk_count']:4d} chunks")
    
    # Step 4: Query examples
    print("\n" + "-" * 80)
    print("🔍 QUERY EXAMPLES")
    print("-" * 80)
    
    query_engine = MultiDocumentQueryEngine(vector_db, graph_builder)
    doc_ids = list(vector_db.collections.keys())
    
    if not doc_ids:
        print("\n⚠️  No documents indexed. Check ./TeXFiles for .tex files.")
        return
    
    # Example queries
    queries = [
        "What is the main methodology?",
        "Describe the mathematical framework",
        "What are the key results?",
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n[Query {i}] '{query}'")
        print(f"  Searching {len(doc_ids)} document(s)...")
        
        try:
            result = query_engine.query_all_documents(
                query_text=query,
                n_results_per_doc=2,
                top_k_docs=None
            )
            
            total = result["total_results"]
            print(f"  Found: {total} relevant chunks")
            
            # Show top result from each doc
            for doc_id, results in result["document_results"].items():
                if results:
                    top_result = results[0]
                    similarity = top_result["similarity"]
                    text_preview = top_result["text"][:100].replace("\n", " ")
                    print(f"    📄 {doc_id} (sim: {similarity:.3f})")
                    print(f"       {text_preview}...")
        
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    # Step 5: Bridge finding
    print("\n" + "-" * 80)
    print("🌉 CROSS-DOCUMENT BRIDGES")
    print("-" * 80)
    
    if len(doc_ids) >= 2:
        print(f"\nSearching for conceptual bridges between documents...")
        
        try:
            bridges = query_engine.find_bridges_between_documents(
                doc_id_1=doc_ids[0],
                doc_id_2=doc_ids[1],
                similarity_threshold=0.65
            )
            
            bridge_count = bridges.get("bridge_count", 0)
            print(f"Found: {bridge_count} bridges")
            
            for i, bridge in enumerate(bridges.get("bridges", [])[:3], 1):
                print(f"\n  Bridge {i}:")
                print(f"    Similarity: {bridge['similarity']:.3f}")
                print(f"    Doc1 section: {bridge['chunk_1']['section']}")
                print(f"    Doc2 section: {bridge['chunk_2']['section']}")
                if bridge['shared_concepts']:
                    print(f"    Shared concepts: {', '.join(bridge['shared_concepts'][:3])}")
        
        except Exception as e:
            print(f"Error finding bridges: {e}")
    else:
        print("\nℹ️  Need at least 2 documents to find bridges.")
    
    # Step 6: Synthesis example
    print("\n" + "-" * 80)
    print("🧠 CROSS-DOCUMENT SYNTHESIS")
    print("-" * 80)
    
    if len(doc_ids) >= 1:
        query = "Explain the core contribution"
        print(f"\nQuery: '{query}'")
        print(f"Synthesizing across {len(doc_ids)} document(s)...\n")
        
        try:
            result = query_engine.query_with_synthesis(
                query_text=query,
                doc_ids=doc_ids[:2] if len(doc_ids) > 1 else doc_ids,
                n_results_per_doc=3
            )
            
            synthesis = result.get("synthesis", "").strip()
            # Truncate for display
            if len(synthesis) > 500:
                synthesis = synthesis[:500] + "..."
            
            print(synthesis)
        
        except Exception as e:
            print(f"Error during synthesis: {e}")
    
    # Final summary
    print("\n" + "=" * 80)
    print("✅ WORKFLOW COMPLETE")
    print("=" * 80)
    print("""
📁 Generated files:
   ./knowledge_graphs/
   └── complete_graph.json              (All nodes and edges)
   └── graph_*.json                     (Per-document graphs)
   └── collection_metadata.json         (Chunk metadata index)

💾 Vector databases:
   ./scientific_rag_db/
   └── doc_*/
       └── chroma.sqlite3              (Vector embeddings per doc)

📚 Next steps:
   1. Inspect ./knowledge_graphs/complete_graph.json for graph structure
   2. Examine individual chunk metadata in ./collection_metadata.json
   3. Try different queries in demo_multi_doc_rag.py
   4. Build a web UI using src.multi_doc_query_engine.MultiDocumentQueryEngine
   5. Enable semantic edges (set build_semantic_edges=True) for deeper analysis
""")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
