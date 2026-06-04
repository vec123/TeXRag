from src.agents.agent_core import call_model

class ResearchAgent:
    def __init__(self, role: str, system_prompt: str):
        self.role = role
        self.system_prompt = system_prompt

    def run(self, context: str, task: str) -> str:
        prompt = f"Task: {task}\n\nRelevant Context:\n{context}"
        return call_model(prompt, self.system_prompt)

# Define your experts
DECOMPOSER = ResearchAgent("Decomposer", "Break complex research queries into 2-3 specific sub-tasks (e.g., 'Extract math', 'Identify mechanism'). Return a JSON list.")
TECHNICAL_EXPERT = ResearchAgent("Technical Expert", "You are a lead engineer. Extract formulas and pseudocode with 0 tolerance for summaries. Prioritize LaTeX and code blocks.")