import json
import networkx as nx
import json
from typing import List, Dict
from src.agent_core import call_model
from src.embeding.embedder_remove import _collection
from src.embeding.embedder_remove import VectorStorage

class BaseEdgeAgent:
    """Base class for relationship extraction agents."""
    def __init__(self, name: str):
        self.name = name

    def execute(self, node_text: str) -> List[Dict[str, str]]:
        raise NotImplementedError

class MathEdgeAgent(BaseEdgeAgent):
    """Extracts formal mathematical dependencies."""
    def execute(self, node_text: str) -> List[Dict[str, str]]:
        system_prompt = (
            "You are a mathematical formalist. Identify relationships between mathematical "
            "objects (e.g., SVD, Eigenvalues, Cholesky) in the text. "
            "Return a JSON list of objects: {'subject': '...', 'predicate': 'is a property of/is calculated via', 'object': '...'}. "
            "Focus on: eigenvectors, eigenspace, singular value decomposition, matrix operations, spectral gaps."
        )
        raw = call_model(node_text, system_prompt)
        try:
            return json.loads(raw)
        except:
            return []

class ContextEdgeAgent(BaseEdgeAgent):
    """Extracts conceptual flow, causality, and procedural relationships."""
    def execute(self, node_text: str) -> List[Dict[str, str]]:
        system_prompt = (
            "You are a technical document analyst. Identify logical flows and conceptual links. "
            "Return a JSON list of objects: {'subject': '...', 'predicate': 'leads to/extends/is a prerequisite for/refines', 'object': '...'}. "
            "Focus on high-level relationships like 'Whitening' -> 'is a prerequisite for' -> 'VAMP'."
        )
        raw = call_model(node_text, system_prompt)
        try:
            return json.loads(raw)
        except:
            return []

class ImplementationEdgeAgent(BaseEdgeAgent):
    """Extracts code-to-theory relationships."""
    def execute(self, node_text: str) -> List[Dict[str, str]]:
        system_prompt = (
            "You are a software engineer. Identify relationships between theory and implementation. "
            "Return a JSON list of objects: {'subject': '...', 'predicate': 'is implemented by/uses library', 'object': '...'}. "
            "Focus on: library calls, functions, or specific algorithmic steps."
        )
        raw = call_model(node_text, system_prompt)
        try:
            return json.loads(raw)
        except:
            return []
        

class EdgeCreator:
    def __init__(self, storage: VectorStorage, agents: list):
        self.storage = storage
        self.agents = agents
        self.graph = nx.MultiDiGraph()

    def discover_edges(self):
        # Get unique nodes
        all_data = self.storage.collection.get()
        node_ids = list(set(meta['node_id'] for meta in all_data['metadatas']))
        
        print(f"🔍 Analyzing {len(node_ids)} nodes for relationships...")

        for source_id in node_ids:
            # Query the collection for similar nodes based on source text
            results = self.storage.query(query_text=self._get_text_by_id(source_id), n_results=5)
            
            for meta in results['metadatas'][0]:
                target_id = meta.get('node_id')
                if not target_id or source_id == target_id:
                    continue
                
                # Check if edge already exists to save LLM tokens/time
                if self.graph.has_edge(source_id, target_id):
                    continue
                
                self._verify_and_add_edges(source_id, target_id)

    def _get_text_by_id(self, node_id: str) -> str:
        # Fetching documents using metadata filter
        res = self.storage.collection.get(where={"node_id": node_id})
        return "\n".join(res['documents']) if res['documents'] else ""

    def _verify_and_add_edges(self, s_id, t_id):
        s_txt = self._get_text_by_id(s_id)
        t_txt = self._get_text_by_id(t_id)
        prompt = f"Analyze relationship:\nChunk A: {s_txt[:400]}\n\nChunk B: {t_txt[:400]}"
        
        for agent in self.agents:
            results = agent.execute(prompt)
            for rel in results:
                self.graph.add_edge(s_id, t_id, 
                                    predicate=rel.get('predicate'), 
                                    type=agent.name)
                print(f"🔗 Added {agent.name} edge: {s_id} -> {t_id}")

    def save_edges_to_json(self, path="knowledge_graph.json"):
        edge_list = [{"source": u, "target": v, **d} for u, v, d in self.graph.edges(data=True)]
        with open(path, "w") as f:
            json.dump(edge_list, f, indent=4)