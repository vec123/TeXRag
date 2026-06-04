import os
import re
import sys
from typing import List, Dict, Any

# Import architectural components from previous stages
from src.node_agents import init_model, NodeDispatcher
from src.embeding.embedder_remove import init_embedder, add_to_vector_storage


def extract_node_contents(file_path: str) -> List[str]:
    """
    Reads a LaTeX file and extracts ONLY the content located strictly 
    between \\begin{formulanode} and \\end{formulanode}.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"❌ Error reading file '{file_path}': {e}")
        return []
        
    # Regex breakdown:
    # \\begin\{formulanode\}(?:\{.*?\})? -> matches the opening tag and any optional bracketed titles like {Optimal Rank-VAMP Model}
    # (.*?) -> Non-greedy capture group capturing ONLY what is inside
    # \\end\{formulanode\} -> matches the closing tag
    node_pattern = re.compile(r'\\begin\{formulanode\}(?:\{.*?\})?(.*?)\\end\{formulanode\}', re.DOTALL)
    
    # Find all internal contents
    raw_contents = node_pattern.findall(content)
    
    # Clean leading/trailing whitespaces or newlines from the isolated content
    cleaned_contents = [text.strip() for text in raw_contents if text.strip()]
    
    return cleaned_contents


def process_input_folder(config: Dict[str, Any]):
    """
    Iterates over all .tex files in the input folder, parses node inner contents,
    and runs them through the multi-agent vectorization pipeline.
    """
    input_folder = config.get("input_folder", "./input_folder")
    
    if not os.path.exists(input_folder):
        print(f"❌ Error: Target input folder '{input_folder}' does not exist.")
        return

    # 1. Initialize System Contexts (Models & Vector Database)
    init_model(config)
    init_embedder(config)
    
    dispatcher = NodeDispatcher(verbose=config.get("verbose_logging", False),
                                 max_keywords=config.get("max_keywords", 5),
                                 max_sentences=config.get("max_sentences", 5),
                                 max_formulas=config.get("max_formulas", 5))
    
    # Fetch all .tex files in the directory
    tex_files = [f for f in os.listdir(input_folder) if f.endswith('.tex')]
    
    if not tex_files:
        print(f"⚠ Warning: No .tex files found in '{input_folder}'.")
        return
        
    print(f"📂 Found {len(tex_files)} .tex file(s) in '{input_folder}'. starting processing run...\n")
    
    node_counter = 0

    # 2. Iterate through each file
    for filename in tex_files:
        file_path = os.path.join(input_folder, filename)
        print(f"📄 Parsing File: {filename}")
        
        # Extract only the inner contents
        inner_nodes = extract_node_contents(file_path)
        
        # 3. Process each isolated node inner text
        for inner_text in inner_nodes:
            node_id = f"node_{node_counter:04d}"
            
            # Pass the clean inner contents to the agent dispatcher
            payloads = dispatcher.process_node(node_id=node_id, raw_node_text=inner_text)
            
            # Update the vector database
            add_to_vector_storage(payloads)
            
            node_counter += 1
            
    print(f"\n✨ Success! Pipeline processed {node_counter} nodes across {len(tex_files)} files.")


