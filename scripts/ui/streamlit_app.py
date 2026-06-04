import re
import os
from dotenv import load_dotenv
import streamlit as st
from conf.conf import SYSTEM_CONFIG
from src.query_agent import RetrievalAgent

load_dotenv()
SYSTEM_CONFIG["input_folder"] = os.getenv("FOLDER", "./input_folder")
SYSTEM_CONFIG["api_key"] = os.getenv("GOOGLE_API_KEY", None)

st.set_page_config(page_title="Scientific RAG Chat", layout="wide")
st.title("Scientific RAG LaTeX Chat")
st.write("Ask questions and inspect the LaTeX source chunks used to build the answer.")

if "agent" not in st.session_state:
    st.session_state.agent = RetrievalAgent(SYSTEM_CONFIG)

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=True):
    user_input = st.text_input("Enter your question", "")
    submitted = st.form_submit_button("Submit")

if submitted and user_input.strip():
    with st.spinner("Retrieving relevant LaTeX source and generating an answer..."):
        result = st.session_state.agent.retrieve_and_answer(
            user_input, with_sources=True
        )
        st.session_state.history.append(
            {
                "question": user_input,
                "answer": result["answer"],
                "aspects": result["query_aspects"],
                "sources": result["retrieved_chunks"],
            }
        )

if st.session_state.history:
    for turn_idx, turn in enumerate(reversed(st.session_state.history), start=1):
        st.markdown(f"### Conversation turn {turn_idx}")
        st.markdown(f"**Question:** {turn['question']}")
        st.markdown("**Answer:**")
        st.info(turn["answer"])

        with st.expander("Review retrieved LaTeX source chunks", expanded=False):
            st.markdown("**Query aspects used for retrieval:**")
            for aspect in turn["aspects"]:
                st.write(f"- {aspect}")

            if not turn["sources"]:
                st.warning("No retrieval chunks were returned for this query.")
            else:
                for idx, chunk in enumerate(turn["sources"], start=1):
                    st.markdown(f"---\n#### Source chunk {idx}")
                    st.write(f"**Retrieved by aspect:** {chunk['query_aspect']}")
                    st.write(f"**Chunk type:** {chunk['metadata'].get('type', 'unknown')}" )
                    st.write(f"**Distance:** {chunk.get('distance')}")
                    st.write(f"**Vector ID:** {chunk.get('id')}")

                    if chunk["metadata"].get("parent_node"):
                        st.markdown("**Original node LaTeX source (parent_node):**")
                        st.code(chunk["metadata"]["parent_node"], language="latex")
                    else:
                        st.markdown("**Original node LaTeX source:** Not available in metadata.")

                    st.markdown("**Retrieved chunk preview:**")
                    st.markdown(chunk["document"])

                    st.markdown("**Raw LaTeX source for retrieved chunk:**")
                    st.code(chunk["document"], language="latex")

        st.write("\n")

st.markdown("---")
st.write(
    "This app uses the existing retrieval agent to query your LaTeX vector store and "
    "renders each retrieved chunk both as source text and as live LaTeX/math preview."
)
