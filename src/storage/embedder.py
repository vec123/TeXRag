import os
from typing import List, Dict, Any
import chromadb
from chromadb.utils import embedding_functions
from src.parsing.tex_parser import LaTeXChunk
from src.graph.graph_builder import GraphNode, GraphEdge


class MultiDocumentVectorDB:
    def __init__(self, db_root_path: str = "./scientific_rag_db", 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L12-v2"):
        self.db_root_path = db_root_path
        self.embedding_model = embedding_model
        self.clients, self.collections = {}, {}
        os.makedirs(db_root_path, exist_ok=True)

    def _get_or_create_collection(self, doc_id: str):
        if doc_id in self.collections:
            return self.collections[doc_id]
        
        doc_db_path = os.path.join(self.db_root_path, f"doc_{doc_id}")
        os.makedirs(doc_db_path, exist_ok=True)
        client = chromadb.PersistentClient(path=doc_db_path)
        self.clients[doc_id] = client
        
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=self.embedding_model)
        collection = client.get_or_create_collection(
            name=f"doc_{doc_id}_chunks",
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine", "doc_id": doc_id}
        )
        self.collections[doc_id] = collection
        print(f"✅ Collection '{doc_id}' at {doc_db_path}")
        return collection

    def ingest_document(self, doc_id: str, chunks: List[LaTeXChunk], 
                       graph_nodes: Dict[str, GraphNode] = None, graph_edges: List[GraphEdge] = None) -> None:
        collection = self._get_or_create_collection(doc_id)
        ids, documents, metadatas = [], [], []

        for chunk in chunks:
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)
            metadata = {
                "doc_id": doc_id, "chunk_id": chunk.chunk_id,
                "section_hierarchy": " > ".join(chunk.section_hierarchy),
                "section_count": len(chunk.section_hierarchy),
                "token_count": chunk.token_count,
                "has_labels": len(chunk.label_tags) > 0,
                "label_tags": "|".join(chunk.label_tags) if chunk.label_tags else "",
                "ref_tags": "|".join(chunk.ref_tags) if chunk.ref_tags else "",
                "source_file": chunk.source_file,
            }
            if graph_edges:
                outgoing = [e.target_id for e in graph_edges if e.source_id == chunk.chunk_id]
                incoming = [e.source_id for e in graph_edges if e.target_id == chunk.chunk_id]
                metadata["outgoing_edges"] = "|".join(outgoing) if outgoing else ""
                metadata["incoming_edges"] = "|".join(incoming) if incoming else ""
                metadata["edge_types"] = "|".join(set(e.edge_type for e in graph_edges if e.source_id == chunk.chunk_id or e.target_id == chunk.chunk_id)) or ""
            metadatas.append(metadata)

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        print(f"📝 Ingested {len(ids)} chunks for '{doc_id}'")

    def query_document(self, doc_id: str, query_text: str, n_results: int = 5) -> List[Dict]:
        if doc_id not in self.collections:
            print(f"⚠ Document '{doc_id}' not found")
            return []
        
        results = self.collections[doc_id].query(query_texts=[query_text], n_results=n_results, include=["documents", "metadatas", "distances"])
        output = []
        if results["ids"] and len(results["ids"]) > 0:
            for chunk_id, doc, metadata, distance in zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]):
                output.append({"chunk_id": chunk_id, "text": doc, "metadata": metadata, "similarity": 1 - distance})
        return output

    def query_multiple_documents(self, doc_ids: List[str], query_text: str, n_results_per_doc: int = 3) -> Dict:
        return {doc_id: self.query_document(doc_id, query_text, n_results_per_doc) for doc_id in doc_ids if self.query_document(doc_id, query_text, 1)}

    def get_all_documents(self) -> Dict:
        return {doc_id: {"doc_id": doc_id, "chunk_count": self.collections[doc_id].count()} for doc_id in self.collections.keys()}

    def export_metadata(self, output_path: str) -> None:
        import json
        all_metadata = {}
        for doc_id, collection in self.collections.items():
            results = collection.get(include=["metadatas"])
            all_metadata[doc_id] = {"chunk_count": len(results["metadatas"]), "chunks": results["metadatas"]}
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_metadata, f, indent=2, ensure_ascii=False)
        print(f"💾 Metadata exported to {output_path}")

    def get_chunk_with_context(self, doc_id: str, chunk_id: str, include_neighbors: bool = True) -> Dict:
        if doc_id not in self.collections:
            return {}
        results = self.collections[doc_id].get(ids=[chunk_id], include=["documents", "metadatas"])
        if not results["ids"]:
            return {}
        chunk_data = {"chunk_id": chunk_id, "text": results["documents"][0], "metadata": results["metadatas"][0]}
        if include_neighbors and results["metadatas"]:
            metadata = results["metadatas"][0]
            chunk_data["neighbors"] = {
                "outgoing": [n for n in metadata.get("outgoing_edges", "").split("|") if n],
                "incoming": [n for n in metadata.get("incoming_edges", "").split("|") if n]
            }
        return chunk_data
