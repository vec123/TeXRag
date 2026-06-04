from typing import List, Dict, Any, Optional
from src.storage.embedder import MultiDocumentVectorDB
from src.graph.graph_builder import GraphBuilder
from src.agents.agent_core import call_model


class MultiDocumentQueryEngine:
    def __init__(self, vector_db: MultiDocumentVectorDB, graph_builder: GraphBuilder = None):
        self.vector_db = vector_db
        self.graph_builder = graph_builder

    def query_single_document(self, doc_id: str, query_text: str, n_results: int = 5) -> Dict:
        results = self.vector_db.query_document(doc_id, query_text, n_results)
        return {"doc_id": doc_id, "query": query_text, "results": results, "num_results": len(results)}

    def query_all_documents(self, query_text: str, n_results_per_doc: int = 5, top_k_docs: int = None) -> Dict:
        all_results = self.vector_db.query_multiple_documents(
            list(self.vector_db.collections.keys()), query_text, n_results_per_doc
        )
        doc_scores = {doc_id: sum(r["similarity"] for r in results) / len(results) if results else 0 
                     for doc_id, results in all_results.items()}
        if top_k_docs and len(doc_scores) > top_k_docs:
            top_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k_docs]
            all_results = {doc_id: all_results[doc_id] for doc_id, _ in top_docs}
        return {"query": query_text, "document_results": all_results, "document_scores": doc_scores, "total_results": sum(len(r) for r in all_results.values())}

    def find_bridges_between_documents(self, doc_id_1: str, doc_id_2: str, similarity_threshold: float = 0.7) -> Dict:
        bridges = []
        col1 = self.vector_db.collections.get(doc_id_1)
        col2 = self.vector_db.collections.get(doc_id_2)
        if not col1 or not col2:
            return {"error": "One or both documents not found"}

        results1 = col1.get(include=["documents", "metadatas"])
        for chunk_id_1, text_1, meta_1 in zip(results1["ids"], results1["documents"], results1["metadatas"]):
            results = col2.query(query_texts=[text_1], n_results=3, include=["documents", "metadatas", "distances"])
            for chunk_id_2, text_2, meta_2, distance in zip(results["ids"][0] if results["ids"] else [], results["documents"][0] if results["documents"] else [], 
                                                             results["metadatas"][0] if results["metadatas"] else [], results["distances"][0] if results["distances"] else []):
                similarity = 1 - distance
                if similarity >= similarity_threshold:
                    bridges.append({
                        "chunk_1": {"doc_id": doc_id_1, "chunk_id": chunk_id_1, "section": meta_1.get("section_hierarchy", "")},
                        "chunk_2": {"doc_id": doc_id_2, "chunk_id": chunk_id_2, "section": meta_2.get("section_hierarchy", "")},
                        "similarity": similarity,
                        "shared_concepts": self._extract_shared_concepts(text_1[:200], text_2[:200])
                    })
        return {"bridge_count": len(bridges), "doc_1": doc_id_1, "doc_2": doc_id_2, "bridges": sorted(bridges, key=lambda x: x["similarity"], reverse=True)[:10]}

    def _extract_shared_concepts(self, text_1: str, text_2: str) -> List[str]:
        try:
            response = call_model(f"Text 1:\n{text_1}\n\nText 2:\n{text_2}\n\nShared concepts:",
                "Identify 3-5 shared concepts, terms, or ideas. Return as comma-separated list.")
            return [c.strip() for c in response.split(",") if c.strip()]
        except:
            return []

    def query_with_synthesis(self, query_text: str, doc_ids: List[str] = None, n_results_per_doc: int = 3) -> Dict:
        if doc_ids is None:
            doc_ids = list(self.vector_db.collections.keys())
        retrieved = self.vector_db.query_multiple_documents(doc_ids, query_text, n_results_per_doc)
        context_parts = [f"\n📄 **{doc_id}**:\n" + "".join(f"   [{i}] (sim: {r['similarity']:.2f}) {r['text'][:150]}...\n" 
                        for i, r in enumerate(results, 1)) for doc_id, results in retrieved.items()]
        try:
            synthesis = call_model(f"Query: {query_text}\n\nSearch results:\n{''.join(context_parts)}\n\nSynthesis:",
                "Synthesize findings from multiple documents. Highlight connections between documents. Cite which document each finding comes from.")
        except Exception as e:
            synthesis = f"Error: {e}"
        return {"query": query_text, "documents_searched": doc_ids, "retrieved_results": retrieved, "synthesis": synthesis}

    def get_chunk_with_neighbors(self, doc_id: str, chunk_id: str) -> Dict:
        chunk_data = self.vector_db.get_chunk_with_context(doc_id, chunk_id, include_neighbors=True)
        if not chunk_data:
            return {}
        neighbors_with_text = {"outgoing": [], "incoming": []}
        if self.graph_builder:
            for neighbor_id in chunk_data.get("neighbors", {}).get("outgoing", []):
                neighbor_chunk = self.vector_db.get_chunk_with_context(doc_id, neighbor_id, include_neighbors=False)
                if neighbor_chunk:
                    neighbors_with_text["outgoing"].append({"chunk_id": neighbor_id, "text_preview": neighbor_chunk["text"][:100], "section": neighbor_chunk["metadata"].get("section_hierarchy", "")})
            for neighbor_id in chunk_data.get("neighbors", {}).get("incoming", []):
                neighbor_chunk = self.vector_db.get_chunk_with_context(doc_id, neighbor_id, include_neighbors=False)
                if neighbor_chunk:
                    neighbors_with_text["incoming"].append({"chunk_id": neighbor_id, "text_preview": neighbor_chunk["text"][:100], "section": neighbor_chunk["metadata"].get("section_hierarchy", "")})
        chunk_data["neighbors_with_text"] = neighbors_with_text
        return chunk_data
