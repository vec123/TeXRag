
import os
import json
import re
from typing import Dict, Any, List
from src.agent_core import init_model, call_model

# =====================================================================
#  MULTI-AGENT DEFINITIONS
# =====================================================================

class BaseAgent:
    """Base structural class for micro-task agents."""
    def __init__(self, name: str):
        self.name = name

    def execute(self, node_text: str) -> Any:
        raise NotImplementedError("Each micro-agent must implement its own execute method.")

class KeywordAgent(BaseAgent):
    """Extracts high-impact keywords, code targets, and key mathematical concepts."""
    def __init__(self):
        super().__init__("Keyword Extraction Agent")

    def execute(self, node_text: str, max_keywords: int = 5) -> List[str]:
        system_prompt = (
            "You are a scientific parsing worker. Your job is to extract high-impact technical "
            "keywords, library paths, framework functions, or mathematical properties from the text. "
            "Return them strictly as a comma-separated list. Do not write an introduction or wrap in code blocks."
            "Limit the output to the top {max_keywords} most relevant keywords or concepts you can find."
            "Less is more here - focus on quality and relevance over quantity. If you find no keywords, return an empty string."       
       )
        prompt = f"Extract key elements from this LaTeX block:\n\n{node_text}"
        raw_output = call_model(prompt, system_prompt)
        
        # Parse into clean list elements
        keywords = [k.strip() for k in raw_output.split(",") if k.strip()]
        return keywords

class SentenceAgent(BaseAgent):
    """Isolates core standalone assertions/prose statements from the structural LaTeX wrapper."""
    def __init__(self):
        super().__init__("Sentence Parsing Agent")

    def execute(self, node_text: str, max_sentences: int = 5) -> List[str]:
        system_prompt = (
            "You are a linguistic extraction worker. Pull out the core semantic sentences or "
            "explanations hidden within this structural LaTeX document. Keep the mathematical notation ($...$) "
            "inside the sentences intact, but strip out list elements like \\item, \\begin, \\end, etc. "
            "Return each clean sentence on a new line. Do not say anything else."
            " Limit the output to the top {max_sentences} most informative sentences you can find."
            "Less is more here - focus on quality and relevance over quantity. If you find no sentences, return an empty string."       
        )
        prompt = f"Extract distinct informational sentences from this block:\n\n{node_text}"
        raw_output = call_model(prompt, system_prompt)
        
        sentences = [s.strip() for s in raw_output.split("\n") if len(s.strip()) > 10]
        return sentences

class FormulaAgent(BaseAgent):
    """Locates and isolates formal formulas or explicit operations."""
    def __init__(self):
        super().__init__("Formula Analyzer Agent")

    def execute(self, node_text: str, max_formulas: int = 5) -> List[str]:
        system_prompt = (
            "You are a mathematics extraction worker. Find all explicit mathematical equations, "
            "matrices, matrix operations (like SVD, Cholesky), or inequalities in this LaTeX code. "
            "Isolate them and present them as clean standalone strings. For each formula, also"
            " provide a one-sentence plain-English description separated from the formula by '||'."
            "Return one formula (optionally with '|| description') per line."
            "Do not include any LaTeX structural commands or prose in the output. Focus only on the mathematical content." \
            " Limit the output to the top {max_formulas} most significant formulas or operations you can find."
            "Less is more here - focus on quality and relevance over quantity. If you find no formulas, return an empty string."       
        )
        prompt = f"Isolate the mathematical components from this node. For each, output: FORMULA || SHORT DESCRIPTION (optional):\n\n{node_text}"
        raw_output = call_model(prompt, system_prompt)

        lines = [f.strip() for f in raw_output.split("\n") if f.strip()]
        parsed = []
        for line in lines:
            if "||" in line:
                formula, desc = [p.strip() for p in line.split("||", 1)]
                parsed.append({"formula": formula, "description": desc})
            else:
                parsed.append({"formula": line, "description": ""})
        return parsed


# =====================================================================
# DISPATCHER & PAYLOAD BUILDER
# =====================================================================

class NodeDispatcher:
    """Manages the lifecycle of processing a block of LaTeX and prepping vectors."""
    def __init__(self, verbose: bool = False, max_keywords: int = 5, max_sentences: int = 5, max_formulas: int = 5):
        self.keyword_agent = KeywordAgent()
        self.sentence_agent = SentenceAgent()
        self.formula_agent = FormulaAgent()
        self.verbose = verbose
        self.max_keywords = max_keywords
        self.max_sentences = max_sentences
        self.max_formulas = max_formulas

    def process_node(self, node_id: str, raw_node_text: str) -> List[Dict[str, Any]]:
        """
        Dispatches tasks to individual agents and builds the payload array.
        Each generated vector text explicitly bundles the parent node context!
        """
        print(f"Processing node {node_id} via Multi-Agent orchestration...")
        
        payloads_to_embed = []

        # Each agent controls how many embeddings to produce for this node.
        # Removed automatic node-index -> vector-count mapping so agent outputs
        # determine the final number of payloads.

        keywords = []
        sentences = []
        formulas = []

        # 1. Dispatch Keyword Task - each keyword is embedded individually
        try:
            keywords = self.keyword_agent.execute(raw_node_text, max_keywords=self.max_keywords)
            for kw in keywords:
                payloads_to_embed.append({
                    "node_id": node_id,
                    "text_to_embed": f"Keyword: {kw}",
                    "metadata": {"type": "keyword", "parent_node": raw_node_text}
                })
        except Exception as e:
            print(f"Error in Keyword Agent: {e}")

        # 2. Dispatch Sentence Task
        try:
            sentences = self.sentence_agent.execute(raw_node_text, max_sentences=self.max_sentences)
            for sentence in sentences:
                payloads_to_embed.append({
                    "node_id": node_id,
                    "text_to_embed": sentence,
                    "metadata": {"type": "sentence", "parent_node": raw_node_text}
                })
        except Exception as e:
            print(f"Error in Sentence Agent: {e}")

        # 3. Dispatch Formula Task - each formula (with optional description) is embedded individually
        try:
            formulas = self.formula_agent.execute(raw_node_text, max_formulas=self.max_formulas)
            for fobj in formulas:
                txt = fobj.get("formula")
                desc = fobj.get("description", "")
                if desc:
                    text_to_embed = f"Formula: {txt} -- Description: {desc}"
                else:
                    text_to_embed = f"Formula: {txt}"
                payloads_to_embed.append({
                    "node_id": node_id,
                    "text_to_embed": text_to_embed,
                    "metadata": {"type": "formula", "parent_node": raw_node_text}
                })
        except Exception as e:
            print(f"Error in Formula Agent: {e}")

        # Include the full chunk as its own vector entry
        payloads_to_embed.append({
            "node_id": node_id,
            "text_to_embed": raw_node_text,
            "metadata": {"type": "full_chunk", "parent_node": raw_node_text}
        })

        # Debug output: show how many vectors each agent contributed
        print(
            f"  -> Keywords: {len(keywords)}, Sentences: {len(sentences)}, "
            f"Formulas: {len(formulas)}, Full chunk: 1, Total vectors: {len(payloads_to_embed)}"
        )

        if self.verbose:
            if keywords:
                print(f"    Keywords: {keywords}")
            if sentences:
                print("    Sentences:")
                for s in sentences:
                    print(f"      - {s}")
            if formulas:
                print("    Formulas:")
                for fobj in formulas:
                    formula = fobj.get("formula")
                    desc = fobj.get("description", "")
                    if desc:
                        print(f"      - {formula} (desc: {desc})")
                    else:
                        print(f"      - {formula}")
            print("    Full chunk text omitted for brevity.")

        return payloads_to_embed


# =====================================================================
# VERIFICATION / EXAMPLE RUN
# =====================================================================

if __name__ == "__main__":
    # Example Configuration using local Ollama instance
    # Switch provider to "groq" or "google" if testing cloud pipelines
    config = {
        "model_name": "llama3",  # replace with your local model tag
        "model_provider": "ollama",
        "ollama_url": "http://localhost:11434/api/generate"
    }
    
    # Initialize backbone
    init_model(config)
    
    sample_node = """
    \\begin{formulanode}{Optimal Rank-VAMP Model}
    \\conceptproperty{Category}{Numerical Linear Algebra / Kinetics}
    \\hrulefill \\medskip
    \\textbf{Interpretation:}
    \\begin{itemize}
        \\item \\textbf{Spectral Gap:} The singular values $\\sigma_i$ of $\\mathbf{M}$ correspond to timescales. If successful, you observe a spectral gap where $\\sigma_k \\gg \\sigma_{k+1}$.
        \\item \\textbf{Whitening:} Use Cholesky decomposition (\\texttt{torch.linalg.cholesky}) for $\\mathbf{C}_0$ to perform the step.
    \\end{itemize}
    \\end{formulanode}
    """
    
    dispatcher = NodeDispatcher()
    
    # Process the node to generate the split multi-vector inputs
    # Set to false to bypass actual local execution if LLM isn't currently running
    run_live_test = False 
    
    if run_live_test:
        results = dispatcher.process_node(node_id="node_001", raw_node_text=sample_node)
        
        print("\n--- Outgoing Processing Results (Ready for Embedder Queue) ---")
        for idx, item in enumerate(results):
            print(f"\n[Payload Entry #{idx+1}] Type: {item['metadata']['type']}")
            print(f"-> Text to Embed: '{item['text_to_embed']}'")
            print(f"-> Linked Parent Preview: {item['metadata']['parent_node'][:60]}...")