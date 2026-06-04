import json
import os
from typing import Dict, List
from src.storage.embedder import MultiDocumentVectorDB
from src.graph.graph_builder import GraphBuilder, GraphEdge
from src.agents.agent_core import call_model, init_model 
from src.agents.researchers.orchestrator import Orchestrator

from conf.conf import SYSTEM_CONFIG


from dotenv import load_dotenv
load_dotenv()
SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY")


class ConversationMemory:
    def __init__(self):
        self.history = []

    def add_turn(self, user_query, bot_response):
        self.history.append({"user": user_query, "bot": bot_response})
        # Keep last 5 turns to manage token window
        if len(self.history) > 5:
            self.history.pop(0)

    def get_formatted_history(self):
        return "\n".join([f"User: {t['user']}\nBot: {t['bot']}" for t in self.history])
    
class MultiDocumentQueryEngine:

    def __init__(self, db_root_path: str, graph_json_path: str, config: Dict = None):
        # Initialize the model at startup
        init_model(config) 
        
        self.vector_db = MultiDocumentVectorDB(db_root_path=db_root_path)
        self.graph_builder = GraphBuilder()
        self.memory = ConversationMemory()
        self.orchestrator = Orchestrator(
            vector_db=self.vector_db, 
            graph_builder=self.graph_builder
        )

        print("Registering 'main' collection...")
        self.vector_db._get_or_create_collection("main")

        if os.path.exists(graph_json_path):
            with open(graph_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self._load_graph_data(data)
        
    def _load_graph_data(self, data: Dict):
            # 1. Load nodes - using the key that exists in your JSON
            for node in data.get("nodes", []):
                # Based on your JSON, 'chunk_id' is definitely the unique identifier
                cid = node.get("chunk_id")
                if cid:
                    self.graph_builder.nodes[cid] = node 
                else:
                    # Fallback if somehow chunk_id is missing
                    print(f"Skipping malformed node: {node}")

            #  Load edges
            # Ensure 'edges' exists in your JSON structure
            raw_edges = data.get("edges", [])
            self.graph_builder.edges = [GraphEdge(**e) for e in raw_edges]

    def query(self, query_text: str, doc_id: str) -> str:
            # Delegate the entire process to the orchestrator
            # The orchestrator will now manage the retrieval and synthesis
            full_response = self.orchestrator.execute(query_text, doc_id)
            
            # Memory update remains here
            self.memory.add_turn(query_text, full_response)
            return full_response

if __name__ == "__main__":
    db_root_path = SYSTEM_CONFIG.get("db_root_path", "./scientific_rag_db")
    graph_path = SYSTEM_CONFIG.get("output_graph_path", "./knowledge_graphs/complete_graph.json")
    graph_json_path = os.path.join(graph_path, "complete_graph.json")
    engine = MultiDocumentQueryEngine(
        db_root_path=db_root_path,
        graph_json_path=graph_json_path,
        config=SYSTEM_CONFIG
    )
    
    print("Agent initialized. Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            break
        response = engine.query(user_input, doc_id="main")
        print(f"Agent: {response}")