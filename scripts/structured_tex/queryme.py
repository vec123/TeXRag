
from conf.conf import SYSTEM_CONFIG
from src.query_agent import RetrievalAgent # Your new agent script
import os
from dotenv import load_dotenv

load_dotenv()

SYSTEM_CONFIG["input_folder"] = os.getenv("FOLDER", "./input_folder")
SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY", None)

def run_chat_loop():
    print("--- LaTeX RAG Agent Initialized ---")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    # Initialize agent once
    agent = RetrievalAgent(SYSTEM_CONFIG)
    
    while True:
        user_input = input("User > ")
        
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
            
        if not user_input.strip():
            continue
            
        try:
            # Generate response
            response = agent.retrieve_and_answer(user_input)
            print(f"\n💡 Agent > {response}\n")
        except Exception as e:
            print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    run_chat_loop()


