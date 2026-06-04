import os
from src.orchestrate_embedding import process_input_folder
from dotenv import load_dotenv
from conf.conf import SYSTEM_CONFIG
# Load environment variables from .env file
load_dotenv()
SYSTEM_CONFIG["input_folder"] = os.getenv("FOLDER", "./input_folder")
SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY", None)

if __name__ == "__main__":
    # Ensure the input directory exists for this demonstration run
   
    # Execute full workflow loop
    # Set to True once your local Ollama instance is up and running!
    RUN_LIVE = True
    if RUN_LIVE:
        process_input_folder(SYSTEM_CONFIG)
    else:
        print(f"Setup complete. Place your .tex files into '{SYSTEM_CONFIG['input_folder']}' and toggle RUN_LIVE = True.")