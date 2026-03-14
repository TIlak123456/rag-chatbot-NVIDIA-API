import streamlit as st
from src.rag_engine import RAGEngine
from src.vector_store import VectorStore
from src.document_loader import DocumentLoader

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_rag_engine():
    """Initialize RAG engine (cached)."""
    try:
        return RAGEngine()
    except ValueError as e:
        return None

def main():
    st.title("🤖 RAG Chatbot")
    st.markdown("Ask questions about your documents!")
    
    with st.sidebar:
        st.header("📚 Document Management")
        
        vector_store = VectorStore()
        doc_count = vector_store.get_document_count()
        st.metric("Indexed Documents", doc_count)
        
        st.markdown("---")
        st.subheader("Add Documents")
        
        uploaded_files = st.file_uploader(
            "Upload files",
            type=['pdf', 'txt', 'md'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            if st.button("Index Uploaded Files"):
                loader = DocumentLoader()
                all_docs = []
                
                for uploaded_file in uploaded_files:
                    import tempfile
                    import os
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name
                    
                    try:
                        docs = loader.load_file(tmp_path)
                        for doc in docs:
                            doc.metadata['filename'] = uploaded_file.name
                        all_docs.extend(docs)
                        st.success(f"Loaded: {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Error loading {uploaded_file.name}: {e}")
                    finally:
                        os.unlink(tmp_path)
                
                if all_docs:
                    vector_store.add_documents(all_docs)
                    st.success(f"Indexed {len(all_docs)} document chunks!")
                    st.rerun()
        
        st.markdown("---")
        st.subheader("Add URL")
        url_input = st.text_input("Enter URL to index")
        if url_input and st.button("Index URL"):
            loader = DocumentLoader()
            try:
                docs = loader.load_url(url_input)
                vector_store.add_documents(docs)
                st.success(f"Indexed {len(docs)} chunks from URL!")
                st.rerun()
            except Exception as e:
                st.error(f"Error loading URL: {e}")
        
        st.markdown("---")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.session_state.rag_engine = None
            st.rerun()
        
        if st.button("Clear All Documents", type="secondary"):
            vector_store.clear()
            st.success("All documents cleared!")
            st.rerun()
    
    rag_engine = get_rag_engine()
    
    if rag_engine is None:
        st.error("⚠️ ANTHROPIC_API_KEY not set. Please add it to your .env file.")
        st.code("ANTHROPIC_API_KEY=your_key_here", language="bash")
        return
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("📄 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- `{source}`")
    
    if prompt := st.chat_input("Ask a question about your documents..."):
        if doc_count == 0:
            st.warning("⚠️ No documents indexed yet. Please upload documents first.")
            return
        
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = rag_engine.query(prompt)
                    answer = result["answer"]
                    sources = result["sources"]
                    
                    st.markdown(answer)
                    
                    if sources:
                        with st.expander("📄 Sources"):
                            unique_sources = list(set(sources))
                            for source in unique_sources:
                                st.markdown(f"- `{source}`")
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                except Exception as e:
                    st.error(f"Error: {e}")


if __name__ == "__main__":
    main()
