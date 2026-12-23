import streamlit as st

from src.backend import respond_stream
from src.embeddings import search,build_chunks

st.title("Intelidf")

if source := st.file_uploader("Upload PDF",type="pdf"):
    if prompt:=st.chat_input("Ask Anything!"):
        with st.chat_message("user"):
            st.write(prompt)
        with st.status("Running"):
            temp_chunks=build_chunks(source)
            st.write_stream(search(prompt,temp_chunks))
        with st.chat_message("ai"):
            st.write_stream(respond_stream(prompt,source,3))
