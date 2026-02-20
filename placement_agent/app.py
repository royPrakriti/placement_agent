import streamlit as st
from rag_pipeline import get_query_engine

st.title("🎯 Placement / Resume Prep Agent")

@st.cache_resource
def load_engine():
    return get_query_engine()

engine = load_engine()

question = st.text_input("Ask your question:")

if st.button("Get Answer"):
    if engine is None:
        st.warning("No documents indexed yet.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            response = engine.query(question)
            st.write(response.response)