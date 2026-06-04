import os
from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions

# Global state for database and embedding model
_db_client = None
_collection = None

def get_collection():
    global _collection
    if _collection is None:
        raise RuntimeError("Embedder storage is not initialized. Run init_embedder(cfg) first.")
    return _collection

def init_embedder(cfg: Dict[str, Any]) -> None:
    """
    Initializes a local Chroma vector database and hooks up the embedding function.
    Expected keys in cfg:
        - 'db_path': directory where the database will persist (e.g., './chroma_db')
        - 'collection_name': name of the vector collection
        - 'embedding_model': HuggingFace model name (e.g., 'all-MiniLM-L6-v2' or 'BAAI/bge-large-en-v1.5')
    """
    global _db_client, _collection
    
    db_path = cfg.get("db_path", "./chroma_db")
    collection_name = cfg.get("collection_name", "latex_rag_nodes")
    model_name = cfg.get("embedding_model", "all-MiniLM-L6-v2")
    
    # Initialize local persistent client
    _db_client = chromadb.PersistentClient(path=db_path)
    
    # Use local embedding function (downloads automatically from Hugging Face on first run)
    local_embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_name
    )
    
    # Get or create the collection
    _collection = _db_client.get_or_create_collection(
        name=collection_name,
        embedding_function=local_embed_fn,
        metadata={"hnsw:space": "cosine"} # Use cosine similarity
    )
    print(f"📦 Local Vector Storage initialized at '{db_path}' using model '{model_name}'")


def add_to_vector_storage(payloads: List[Dict[str, Any]]) -> None:
    """
    Ingests payloads into the vector database.
    Each payload dictionary must strictly contain:
        - 'node_id': Identifies the source block
        - 'text_to_embed': The sub-chunk text (sentence, keyword list, etc.) to index
        - 'metadata': Context dict containing 'type' and 'parent_node'
    """
    global _collection
    if _collection is None:
        raise RuntimeError("Embedder storage is not initialized. Run init_embedder(cfg) first.")
        
    if not payloads:
        return

    documents = []
    metadatas = []
    ids = []
    
    for idx, item in enumerate(payloads):
        documents.append(item["text_to_embed"])
        
        # Flatten and sanitize metadata fields for Chroma compatibility (must be primitive types)
        meta = {
            "node_id": item["node_id"],
            "type": item["metadata"]["type"],
            "parent_node": item["metadata"]["parent_node"]
        }
        metadatas.append(meta)
        
        # Create a unique sub-document identifier
        ids.append(f"{item['node_id']}_{item['metadata']['type']}_{idx}")
        
    # Bulk insert into vector database
    _collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    print(f"Successfully vectorized and stored {len(payloads)} vectors pointing to node: {payloads[0]['node_id']}")


def query_storage(query_text: str, n_results: int = 2) -> List[Dict[str, Any]]:
    """
    Utility search function to query your local storage and return matches.
    """
    global _collection
    if _collection is None:
        raise RuntimeError("Embedder storage is not initialized.")
        
    results = _collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    return results


class VectorStorage:
    def __init__(self, cfg: Dict[str, Any]):
        db_path = cfg.get("db_path", "./chroma_db")
        collection_name = cfg.get("collection_name", "latex_rag_nodes")
        
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=cfg.get("embedding_model", "all-MiniLM-L6-v2")
            ),
            metadata={"hnsw:space": "cosine"}
        )

    def query(self, query_text: str, n_results: int = 2):
        return self.collection.query(query_texts=[query_text], n_results=n_results)
    
    def get_all(self):
        return self.collection.get()