import os
import json
from src.embeding.embedder_remove import init_embedder
from src.agent_core import init_model
from src.node_agents import RelationAgent
from conf.conf import SYSTEM_CONFIG
import chromadb

def get_all_nodes(db_path="./latex_vector_db", collection_name="latex_rag_nodes"):
    """
    Helper to fetch all nodes from the ChromaDB. 
    Assumes each node is stored with its full text in the metadata or document.
    """

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(name=collection_name)
    
    # Fetch all documents and their metadata
    results = collection.get(include=['documents', 'metadatas'])
    
    # Deduplicate nodes by node_id
    unique_nodes = {}
    for doc, meta in zip(results['documents'], results['metadatas']):
        node_id = meta.get('node_id')
        if node_id and node_id not in unique_nodes:
            unique_nodes[node_id] = doc
            
    return unique_nodes

def build_graph(config, output_file="knowledge_graph.json"):
    """
    Iterates over all nodes and uses the RelationAgent to determine connections.
    """
    init_model(config)
    
    print("🔍 Fetching nodes from database...")
    nodes = get_all_nodes()
    node_ids = list(nodes.keys())
    print(f"📂 Found {len(node_ids)} unique nodes.")
    
    relation_agent = RelationAgent()
    edges = []
    
    # Iterate through pairs
    print("🔗 Analyzing relationships between nodes (this may take time)...")
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            id_a = node_ids[i]
            id_b = node_ids[j]
            
            # Use the agent to find relation
            relation = relation_agent.execute(nodes[id_a], nodes[id_b])
            
            if relation != "NONE":
                print(f"Found edge: {id_a} --[{relation}]--> {id_b}")
                edges.append({
                    "source": id_a,
                    "target": id_b,
                    "type": relation
                })
    
    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(edges, f, indent=4)
        
    print(f"✨ Graph construction complete. Saved {len(edges)} edges to '{output_file}'.")

if __name__ == "__main__":
    build_graph(SYSTEM_CONFIG)