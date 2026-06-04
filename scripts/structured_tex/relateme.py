from src.agents.edge.edge_agents import EdgeCreator, MathEdgeAgent, ContextEdgeAgent, ImplementationEdgeAgent
from src.embeding.embedder_remove import VectorStorage
from src.agent_core import init_model # Add this import
from conf.conf import SYSTEM_CONFIG

if __name__ == "__main__":
    # 1. Initialize the LLM backbone
    init_model(SYSTEM_CONFIG)
    
    # 2. Initialize DB
    db = VectorStorage(SYSTEM_CONFIG)
    
    # 3. Initialize Agents
    agents = [
        MathEdgeAgent("Math"),
        ContextEdgeAgent("Context"),
        ImplementationEdgeAgent("Implementation")
    ]
    
    # 4. Initialize and run creator
    creator = EdgeCreator(db, agents)
    creator.discover_edges()
    creator.save_edges_to_json()