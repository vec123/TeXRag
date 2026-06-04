from src.embeding.embedder_remove import init_embedder, query_storage
from src.agents.agent_core import init_model, call_model
from src.agents.node.node_agents import KeywordAgent, SentenceAgent, FormulaAgent

from typing import Dict, Any, List

class RetrievalAgent:
    def __init__(self, config: Dict[str, Any]):
        # 1. Initialize the environment
        init_model(config)
        init_embedder(config)
        self.n_results = config.get("n_retrieval_results", 2)
        # 2. Instantiate agents
        self.agents = {
            "keyword": KeywordAgent(),
            "sentence": SentenceAgent(),
            "formula": FormulaAgent()
        }

    def _decompose_query(self, user_query: str) -> List[str]:
        """Uses all agents to extract different aspects of the user's intent."""
        search_queries = []
        
        # Keyword extraction
        kws = self.agents["keyword"].execute(user_query)
        search_queries.extend([f"Keyword: {k}" for k in kws if k])
        
        # Sentence extraction
        sents = self.agents["sentence"].execute(user_query)
        search_queries.extend([s for s in sents if s])
        
        # Formula extraction
        formulas = self.agents["formula"].execute(user_query)
        for fobj in formulas:
            if fobj.get("formula"):
                search_queries.append(f"Formula: {fobj.get('formula')}")
        
        return list(dict.fromkeys(search_queries))

    def _fetch_retrieved_chunks(self, aspects: List[str]) -> List[Dict[str, Any]]:
        all_chunks = []

        for aspect in aspects:
            results = query_storage(aspect, n_results=self.n_results)
            if not results or "documents" not in results:
                continue

            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            ids = results.get("ids", [[]])[0]
            distances = results.get("distances", [[]])[0]

            for idx, document in enumerate(documents):
                if not document:
                    continue

                metadata = metadatas[idx] if idx < len(metadatas) else {}
                all_chunks.append({
                    "query_aspect": aspect,
                    "document": document,
                    "metadata": metadata,
                    "id": ids[idx] if idx < len(ids) else None,
                    "distance": distances[idx] if idx < len(distances) else float("inf"),
                })

        # Deduplicate by parent_node if available, otherwise by document text.
        unique_by_key = {}
        for chunk in all_chunks:
            parent_node = chunk["metadata"].get("parent_node")
            key = parent_node if parent_node else chunk["document"]
            existing = unique_by_key.get(key)
            if existing is None or chunk["distance"] < existing["distance"]:
                unique_by_key[key] = chunk

        unique_chunks = list(unique_by_key.values())
        unique_chunks.sort(key=lambda item: item["distance"] if item["distance"] is not None else float("inf"))

        return unique_chunks[: self.n_results]

    def retrieve_and_answer(self, user_query: str, with_sources: bool = False):
        aspects = self._decompose_query(user_query)
        retrieved_chunks = self._fetch_retrieved_chunks(aspects)

        unique_context = "\n\n".join([chunk["document"] for chunk in retrieved_chunks])

        system_prompt = (
            "You are a scientific research assistant. Use the provided LaTeX-based context "
            "to answer the question. "
            "Focus on technical accuracy and mathematical notation."
        )

        final_prompt = f"Context:\n{unique_context}\n\nQuestion: {user_query}\nAnswer:"
        answer = call_model(final_prompt, system_prompt)

        response = {
            "answer": answer,
            "query_aspects": aspects,
            "retrieved_chunks": retrieved_chunks,
        }

        return response if with_sources else answer

# --- Usage ---
if __name__ == "__main__":
    from conf.conf import SYSTEM_CONFIG
    
    agent = RetrievalAgent(SYSTEM_CONFIG)
    query = "How do I perform whitening in the VAMP model?"
    response = agent.retrieve_and_answer(query)
    print(f"\n💡 Answer:\n{response}")