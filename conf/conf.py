# Global configuration profile
SYSTEM_CONFIG = {
    # LLM Inference settings
   # "model_name": "phi:latest", 
    "model_name": "gemini-2.5-flash", 
    
    "model_provider": "google",
    "ollama_url": "http://localhost:11434/api/generate",
    
    # ===== MULTI-DOCUMENT GRAPH RAG SETTINGS =====
    
    # LaTeX Parsing & Chunking
    "max_tokens_per_chunk": 1000,  # Target tokens per chunk (hybrid chunking respects this)
    "tokens_per_word": 1.3,  # Conversion ratio for token estimation
    
    # Vector DB settings (per-document collections)
    "db_path": "./google_vector_db",
    "collection_name": "transfer-operators",
    "embedding_model": "sentence-transformers/all-MiniLM-L12-v2",
    
    # Graph building
    "build_semantic_edges": False,  # If True, use LLM to find semantic relationships (expensive)
    "max_edges_per_chunk": 3,  # For semantic edge detection
    
    # Legacy settings (kept for backward compatibility)
    "max_keywords": 7,  # Max keywords to extract per node
    "max_sentences": 7,  # Max sentences to extract per node
    "max_formulas": 7,   # Max formulas to extract per node
    "n_retrieval_results": 5,  # Number of documents to retrieve per query aspect
        
    # Folder settings
    "input_folder": "./TeXFiles/EquiJump",  # Folder containing .tex files
    "output_graph_path": "./Graphs/EquiJump/knowledge_graphs",
    "db_root_path": "./VectorDB/EquiJump/rag_db",    
    # Debug / verbose logging
    "verbose_logging": True


}
