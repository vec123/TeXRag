import json
import os
import re
import datetime
from src.agents.researchers.agents import DECOMPOSER, TECHNICAL_EXPERT

def log_orchestration(log_data: str):
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(f"{log_dir}/orchestrator.log", "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {log_data}\n{'-'*50}\n")

class Orchestrator:
    def __init__(self, vector_db, graph_builder):
        self.vector_db = vector_db
        self.graph_builder = graph_builder

    def execute(self, query_text: str, doc_id: str):
        log_orchestration(f"STARTING EXECUTION: {query_text}")
        
        # 1. Decompose
        raw_tasks = DECOMPOSER.run("", f"Decompose this query into a list of 2-3 focused sub-tasks: {query_text}. Return only a JSON list of strings.")
        log_orchestration(f"RAW DECOMPOSITION OUTPUT: {raw_tasks}")
        
        json_match = re.search(r'\[.*\]', raw_tasks, re.DOTALL)
        if json_match:
            tasks = json.loads(json_match.group(0))
        else:
            tasks = [query_text]
        log_orchestration(f"PARSED TASKS: {tasks}")
        
        full_context = []
        for task in tasks:
            # 2. Focused Retrieval
            results = self.vector_db.query_document(doc_id, task, n_results=3)
            log_orchestration(f"RETRIEVED {len(results)} chunks for task: '{task}'")
            
            # 3. Graph Traversal
            for res in results:
                full_context.append(f"Primary: {res['text']}")
                chunk_id = res["chunk_id"]
                neighbors = self.graph_builder.get_neighbors(chunk_id)
                
                log_orchestration(f"WALKING GRAPH for chunk {chunk_id}. Found {len(neighbors)} neighbors.")
                for nid in neighbors[:2]:
                    node = self.graph_builder.nodes.get(nid)
                    if node:
                        full_context.append(f"Context/Definition: {node.get('text', '')}")
                        log_orchestration(f"ADDED CONTEXT: {nid}")
        
        # 4. Expert Synthesis
        log_orchestration("SENDING CONTEXT TO TECHNICAL_EXPERT")
        response = TECHNICAL_EXPERT.run("\n".join(full_context), query_text)
        log_orchestration("SYNTHESIS COMPLETE.")
        
        return response