
import sys
import os

# Add the project root to sys.path
# This ensures 'src' and 'scripts' can be imported regardless of how you run the app
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, project_root)

import sys
import os
import streamlit as st
from scripts.unstructured_tex.query_multi_doc_graph import MultiDocumentQueryEngine
from conf.conf import SYSTEM_CONFIG
from dotenv import load_dotenv

load_dotenv()
SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY")

# 1. Initialize Engine
db_root_path = SYSTEM_CONFIG.get("db_root_path", "./scientific_rag_db")
graph_path = SYSTEM_CONFIG.get("output_graph_path", "./knowledge_graphs/complete_graph.json")
graph_json_path = os.path.join(graph_path, "complete_graph.json")

if "engine" not in st.session_state:
    st.session_state.engine = MultiDocumentQueryEngine(
        db_root_path=db_root_path,
        graph_json_path=graph_json_path,
        config=SYSTEM_CONFIG
    )

st.title("🧪 Scientific RAG Assistant")

# Helper function to parse and display
def display_response(response_text):
    if "<thinking>" in response_text and "</thinking>" in response_text:
        try:
            parts = response_text.split("</thinking>")
            # Extract thinking content safely
            thinking = parts[0].split("<thinking>", 1)[1]
            answer = parts[1]
            
            with st.expander("🤔 View Research Process"):
                st.markdown(thinking)
            st.markdown(answer)
        except (IndexError, AttributeError):
            st.markdown(response_text)
    else:
        st.markdown(response_text)

# 2. UI: Conversation Display
for chat in st.session_state.engine.memory.history:
    with st.chat_message("user"):
        st.write(chat["user"])
    with st.chat_message("assistant"):
        display_response(chat["bot"])

# 3. UI: Chat Input
if prompt := st.chat_input("Ask about the transferable wavefunction method..."):
    with st.chat_message("user"):
        st.write(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Analyzing and synthesizing..."):
            full_response = st.session_state.engine.query(prompt, doc_id="main")
            display_response(full_response)