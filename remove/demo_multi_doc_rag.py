"""
Demo: Multi-Document Graph RAG System

Shows how to:
1. Build a graph from raw .tex files
2. Query single and multiple documents
3. Find bridges between documents
4. Get graph-aware context
"""

from scripts.unstructured_tex.build_multi_doc_graph import build_multi_document_graph
from src.query.multi_doc_query_engine import MultiDocumentQueryEngine
from conf.conf import SYSTEM_CONFIG
import json


def main():
    print("\n" + "=" * 80)
    print("MULTI-DOCUMENT GRAPH RAG DEMO")
    print("=" * 80)
    
    # ========================================================================
    # PHASE 1: BUILD THE GRAPH
    # ========================================================================
    print("\n📖 Building graph from .tex files in ./TeXFiles...")
    
    vector_db, all_chunks, graph_builder = build_multi_document_graph(
        input_folder="./TeXFiles",
        output_graph_path="./knowledge_graphs",
        db_root_path="./scientific_rag_db",
        config=SYSTEM_CONFIG,
        build_semantic_edges=False,  # Set to True to use LLM (slower but more thorough)
    )
    
    if not vector_db:
        print("❌ Failed to build graph")
        return
    
    # ========================================================================
    # PHASE 2: QUERY EXAMPLES
    # ========================================================================
    print("\n" + "=" * 80)
    print("🔍 QUERY EXAMPLES")
    print("=" * 80)
    
    # Initialize query engine
    query_engine = MultiDocumentQueryEngine(vector_db, graph_builder)
    
    # Example 1: Single document query
    print("\n[Example 1] Query single document...")
    doc_ids = list(vector_db.collections.keys())
    if doc_ids:
        result = query_engine.query_single_document(
            doc_id=doc_ids[0],
            query_text="What is the main methodology described?",
            n_results=3
        )
        print(f"   Document: {result['doc_id']}")
        print(f"   Results: {result['num_results']}")
        for i, res in enumerate(result['results'][:1], 1):
            print(f"   [{i}] (sim: {res['similarity']:.3f}) {res['text'][:80]}...")
    
    # Example 2: Query all documents
    print("\n[Example 2] Query all documents...")
    result = query_engine.query_all_documents(
        query_text="Transfer operators",
        n_results_per_doc=2
    )
    print(f"   Total results: {result['total_results']}")
    for doc_id, results in result['document_results'].items():
        print(f"   - {doc_id}: {len(results)} results")
    
    # Example 3: Cross-document synthesis
    print("\n[Example 3] Cross-document synthesis...")
    if len(doc_ids) >= 2:
        result = query_engine.query_with_synthesis(
            query_text="methodological comparison",
            doc_ids=doc_ids[:2],
            n_results_per_doc=2
        )
        print(f"   Documents searched: {result['documents_searched']}")
        print(f"   Synthesis preview:")
        print(f"   {result['synthesis'][:200]}...")
    
    # Example 4: Find bridges between documents
    print("\n[Example 4] Finding bridges between documents...")
    if len(doc_ids) >= 2:
        bridges_result = query_engine.find_bridges_between_documents(
            doc_id_1=doc_ids[0],
            doc_id_2=doc_ids[1] if len(doc_ids) > 1 else doc_ids[0],
            similarity_threshold=0.65
        )
        print(f"   Bridges found: {bridges_result['bridge_count']}")
        for i, bridge in enumerate(bridges_result['bridges'][:2], 1):
            print(f"   [{i}] Similarity: {bridge['similarity']:.3f}")
            print(f"       Doc1 section: {bridge['chunk_1']['section']}")
            print(f"       Doc2 section: {bridge['chunk_2']['section']}")
            print(f"       Shared concepts: {', '.join(bridge['shared_concepts'][:2])}")
    
    # Example 5: Get chunk with neighbors (graph context)
    print("\n[Example 5] Get chunk with graph neighbors...")
    if doc_ids and graph_builder and graph_builder.nodes:
        # Pick a random node
        node_id = list(graph_builder.nodes.keys())[0]
        doc_id = graph_builder.nodes[node_id].doc_id
        
        chunk_data = query_engine.get_chunk_with_neighbors(doc_id, node_id)
        print(f"   Chunk ID: {chunk_data.get('chunk_id', 'N/A')}")
        print(f"   Text: {chunk_data.get('text', '')[:80]}...")
        
        neighbors = chunk_data.get('neighbors_with_text', {})
        print(f"   Outgoing neighbors: {len(neighbors.get('outgoing', []))}")
        print(f"   Incoming neighbors: {len(neighbors.get('incoming', []))}")
        
        for i, neighbor in enumerate(neighbors.get('outgoing', [])[:1], 1):
            print(f"      → {neighbor['chunk_id']} ({neighbor['section']})")
    
    # ========================================================================
    # PHASE 3: COLLECTION STATISTICS
    # ========================================================================
    print("\n" + "=" * 80)
    print("📊 COLLECTION STATISTICS")
    print("=" * 80)
    
    docs_info = vector_db.get_all_documents()
    for doc_id, info in docs_info.items():
        print(f"\n📄 {doc_id}")
        print(f"   Chunks: {info['chunk_count']}")
    
    # Graph statistics
    if graph_builder:
        print(f"\n🔗 Graph Statistics")
        print(f"   Nodes: {len(graph_builder.nodes)}")
        print(f"   Edges: {len(graph_builder.edges)}")
        
        edge_types = {}
        for edge in graph_builder.edges:
            edge_types[edge.edge_type] = edge_types.get(edge.edge_type, 0) + 1
        
        for etype, count in edge_types.items():
            print(f"   - {etype}: {count}")
    
    print("\n" + "=" * 80)
    print("✅ DEMO COMPLETE")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Modify queries in this script and re-run")
    print("  2. Inspect ./knowledge_graphs/ for exported graphs")
    print("  3. Explore ./scientific_rag_db/ for vector collections")
    print("  4. Build a web UI with query_engine methods")
    print("\n")


if __name__ == "__main__":
    main()
