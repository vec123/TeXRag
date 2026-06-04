"""
Multi-Document Vector Storage System

Manages per-document Chroma collections with graph metadata.
Enables cross-document queries and bridge finding.
"""

import os
from typing import List, Dict, Any, Tuple
import chromadb
from chromadb.utils import embedding_functions
from src.parsing.tex_parser import LaTeXChunk
from src.graph.graph_builder import GraphNode, GraphEdge


class MultiDocumentVectorDB:
    """
    Manages multiple Chroma collections (one per document).
    Each collection stores chunks with full graph metadata.
    """
    
    def __init__(self, db_root_path: str = "./scientific_rag_db", 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L12-v2"):
        """
        Args:
            db_root_path: Root directory for all document databases
            embedding_model: HuggingFace embedding model name
        """
        self.db_root_path = db_root_path
        self.embedding_model = embedding_model
        self.clients: Dict[str, chromadb.PersistentClient] = {}
        self.collections: Dict[str, Any] = {}  # doc_id -> collection
        
        os.makedirs(db_root_path, exist_ok=True)
    
    def _get_or_create_collection(self, doc_id: str) -> Any:
        """Get or create a Chroma collection for a document."""
        if doc_id in self.collections:
            return self.collections[doc_id]
        
        # Create per-document database path
        doc_db_path = os.path.join(self.db_root_path, f"doc_{doc_id}")
        
        print(f"DEBUG: Attempting to connect to ChromaDB at: {doc_db_path}")

        os.makedirs(doc_db_path, exist_ok=True)
        
        # Create persistent client for this document
        client = chromadb.PersistentClient(path=doc_db_path)
        self.clients[doc_id] = client
        
        # Create embedding function
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.embedding_model
        )
        
        # Get or create collection
        collection = client.get_or_create_collection(
            name=f"doc_{doc_id}_chunks",
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine", "doc_id": doc_id}
        )
        
        self.collections[doc_id] = collection
        print(f"✅ Collection initialized for doc '{doc_id}' at {doc_db_path}")
        
        return collection
    
    def ingest_document(self, doc_id: str, chunks: List[LaTeXChunk], 
                       graph_nodes: Dict[str, GraphNode] = None,
                       graph_edges: List[GraphEdge] = None) -> None:
        """
        Ingest a document's chunks into its dedicated Chroma collection.
        
        Args:
            doc_id: Document identifier
            chunks: List of LaTeXChunk objects
            graph_nodes: Graph node information (optional)
            graph_edges: Graph edge information (optional)
        """
        collection = self._get_or_create_collection(doc_id)
        
        # Prepare payloads for storage
        ids = []
        documents = []
        metadatas = []
        
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            ids.append(chunk_id)
            documents.append(chunk.text)
            
            # Build rich metadata
            metadata = {
                "doc_id": doc_id,
                "chunk_id": chunk_id,
                "section_hierarchy": " > ".join(chunk.section_hierarchy),
                "section_count": len(chunk.section_hierarchy),
                "token_count": chunk.token_count,
                "has_labels": len(chunk.label_tags) > 0,
                "label_tags": "|".join(chunk.label_tags) if chunk.label_tags else "",
                "ref_tags": "|".join(chunk.ref_tags) if chunk.ref_tags else "",
                "source_file": chunk.source_file,
            }
            
            # Add graph metadata if available
            if graph_nodes and chunk_id in graph_nodes:
                graph_node = graph_nodes[chunk_id]
                metadata["graph_labels"] = "|".join(graph_node.label_tags)
            
            # Add edge information (which chunks this one connects to)
            if graph_edges:
                outgoing_edges = [e.target_id for e in graph_edges if e.source_id == chunk_id]
                incoming_edges = [e.source_id for e in graph_edges if e.target_id == chunk_id]
                edge_types = set(e.edge_type for e in graph_edges 
                               if e.source_id == chunk_id or e.target_id == chunk_id)
                
                metadata["outgoing_edges"] = "|".join(outgoing_edges) if outgoing_edges else ""
                metadata["incoming_edges"] = "|".join(incoming_edges) if incoming_edges else ""
                metadata["edge_types"] = "|".join(edge_types) if edge_types else ""
            
            metadatas.append(metadata)
        
        # Add to collection
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        
        print(f"📝 Ingested {len(ids)} chunks for document '{doc_id}'")
    
    def query_document(self, doc_id: str, query_text: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """
        Query a single document's collection.
        
        Args:
            doc_id: Document to query
            query_text: Query string
            n_results: Number of results to return
            
        Returns:
            List of result dictionaries with text, metadata, and similarity
        """
        if doc_id not in self.collections:
            print(f"⚠ Document '{doc_id}' not found in collections")
            return []
        
        collection = self.collections[doc_id]
        
        results = collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Transform results to friendly format
        output = []
        if results and results["ids"] and len(results["ids"]) > 0:
            for chunk_id, doc, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                # Convert distance to similarity (cosine distance to similarity)
                similarity = 1 - distance
                output.append({
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": metadata,
                    "similarity": similarity,
                })
        
        return output
    
    def query_multiple_documents(self, doc_ids: List[str], query_text: str, 
                                n_results_per_doc: int = 3) -> Dict[str, List[Dict]]:
        """
        Query multiple documents and return results organized by doc_id.
        
        Args:
            doc_ids: List of document IDs to query
            query_text: Query string
            n_results_per_doc: Results per document
            
        Returns:
            Dictionary mapping doc_id -> list of results
        """
        all_results = {}
        
        for doc_id in doc_ids:
            results = self.query_document(doc_id, query_text, n_results_per_doc)
            if results:
                all_results[doc_id] = results
        
        return all_results
    
    def get_collection_stats(self, doc_id: str) -> Dict[str, Any]:
        """Get statistics about a document's collection."""
        if doc_id not in self.collections:
            return {}
        
        collection = self.collections[doc_id]
        count = collection.count()
        
        return {
            "doc_id": doc_id,
            "chunk_count": count,
            "collection_name": collection.name,
        }
    
    def get_all_documents(self) -> Dict[str, Dict[str, Any]]:
        """Get info about all ingested documents."""
        docs_info = {}
        for doc_id in self.collections.keys():
            docs_info[doc_id] = self.get_collection_stats(doc_id)
        return docs_info
    
    def export_metadata(self, output_path: str) -> None:
        """Export all collections' metadata as JSON for analysis."""
        import json
        
        all_metadata = {}
        
        for doc_id, collection in self.collections.items():
            results = collection.get(include=["metadatas"])
            all_metadata[doc_id] = {
                "chunk_count": len(results["metadatas"]),
                "chunks": results["metadatas"]
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_metadata, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Metadata exported to {output_path}")
    
    def get_chunk_with_context(self, doc_id: str, chunk_id: str, 
                              include_neighbors: bool = True) -> Dict[str, Any]:
        """
        Get a specific chunk with its full context (including graph neighbors).
        """
        if doc_id not in self.collections:
            return {}
        
        collection = self.collections[doc_id]
        results = collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"]
        )
        
        if not results["ids"]:
            return {}
        
        chunk_data = {
            "chunk_id": chunk_id,
            "text": results["documents"][0],
            "metadata": results["metadatas"][0],
        }
        
        # Add graph neighbors if requested
        if include_neighbors and results["metadatas"]:
            metadata = results["metadatas"][0]
            
            neighbors = {
                "outgoing": metadata.get("outgoing_edges", "").split("|") if metadata.get("outgoing_edges") else [],
                "incoming": metadata.get("incoming_edges", "").split("|") if metadata.get("incoming_edges") else [],
            }
            neighbors["outgoing"] = [n for n in neighbors["outgoing"] if n]  # Remove empty strings
            neighbors["incoming"] = [n for n in neighbors["incoming"] if n]
            
            chunk_data["neighbors"] = neighbors
        
        return chunk_data
