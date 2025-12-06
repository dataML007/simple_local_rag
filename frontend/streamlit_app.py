"""
Streamlit frontend for the RAG system.
Provides a user-friendly interface for uploading documents and asking questions.
"""
import streamlit as st
import requests
import os
from typing import Optional
from pathlib import Path


# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def initialize_session_state():
    """Initialize session state variables for conversation memory."""
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = None
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "documents" not in st.session_state:
        st.session_state.documents = []


def upload_document(file) -> Optional[dict]:
    """
    Upload a PDF document to the backend API.
    
    Args:
        file: Uploaded file object from Streamlit
        
    Returns:
        Response dictionary or None on error
    """
    try:
        files = {"file": (file.name, file.read(), "application/pdf")}
        response = requests.post(f"{API_BASE_URL}/upload", files=files)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error uploading document: {response.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Error uploading document: {str(e)}")
        return None


def list_documents() -> list:
    """
    Fetch list of all indexed documents from the backend.
    
    Returns:
        List of document dictionaries
    """
    try:
        response = requests.get(f"{API_BASE_URL}/documents")
        
        if response.status_code == 200:
            data = response.json()
            return data.get("documents", [])
        else:
            st.error(f"Error fetching documents: {response.json().get('detail', 'Unknown error')}")
            return []
    except Exception as e:
        st.error(f"Error fetching documents: {str(e)}")
        return []


def ask_question(question: str, conversation_id: Optional[str] = None) -> Optional[dict]:
    """
    Send a question to the backend API and get an answer.
    
    Args:
        question: User's question
        conversation_id: Optional conversation ID for context
        
    Returns:
        Response dictionary or None on error
    """
    try:
        payload = {
            "question": question,
            "conversation_id": conversation_id,
            "top_k": 5
        }
        
        response = requests.post(f"{API_BASE_URL}/query", json=payload)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error processing question: {response.json().get('detail', 'Unknown error')}")
            return None
    except Exception as e:
        st.error(f"Error processing question: {str(e)}")
        return None


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Simple Local RAG",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Simple Local RAG System")
    st.markdown("Upload PDF documents and ask questions using AI-powered retrieval")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar for navigation and document management
    with st.sidebar:
        st.header("📄 Documents")
        
        # Refresh documents button
        if st.button("🔄 Refresh Documents", use_container_width=True):
            st.session_state.documents = list_documents()
            st.rerun()
        
        # Load documents on first run
        if not st.session_state.documents:
            st.session_state.documents = list_documents()
        
        # Display documents
        if st.session_state.documents:
            st.subheader(f"Indexed Documents ({len(st.session_state.documents)})")
            for doc in st.session_state.documents:
                with st.expander(f"📄 {doc['filename']}"):
                    st.write(f"**ID:** `{doc['document_id']}`")
                    st.write(f"**Chunks:** {doc['chunk_count']}")
                    st.write(f"**Uploaded:** {doc['uploaded_at'][:10]}")
                    st.write(f"**Description:** {doc['description'][:200]}...")
        else:
            st.info("No documents indexed yet. Upload a PDF to get started!")
        
        # Upload section in sidebar
        st.divider()
        st.header("⬆️ Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF file to index it in the vector database"
        )
        
        if uploaded_file is not None:
            if st.button("📤 Upload & Index", use_container_width=True):
                with st.spinner("Uploading and processing document..."):
                    result = upload_document(uploaded_file)
                    if result:
                        st.success(f"✅ Document '{result['filename']}' indexed successfully!")
                        st.info(f"Document ID: `{result['document_id']}`\nChunks: {result['chunk_count']}")
                        # Refresh documents list
                        st.session_state.documents = list_documents()
                        st.rerun()
        
        # Conversation management
        st.divider()
        st.header("💬 Conversation")
        if st.session_state.conversation_id:
            st.success(f"Active conversation")
            st.code(st.session_state.conversation_id[:20] + "...", language=None)
            if st.button("🔄 New Conversation", use_container_width=True):
                st.session_state.conversation_id = None
                st.session_state.chat_history = []
                st.rerun()
        else:
            st.info("Start asking questions to begin a conversation")
    
    # Main content area
    tab1, tab2 = st.tabs(["💬 Chat", "📊 About"])
    
    with tab1:
        st.header("Ask Questions")
        
        # Display chat history
        if st.session_state.chat_history:
            st.subheader("Conversation History")
            for i, message in enumerate(st.session_state.chat_history):
                role = message["role"]
                content = message["content"]
                
                if role == "user":
                    with st.chat_message("user"):
                        st.write(content)
                else:
                    with st.chat_message("assistant"):
                        st.write(content)
                        
                        # Show sources if available (from source_info or sources)
                        if "source_info" in message and message["source_info"]:
                            with st.expander("📚 Top Sources", expanded=False):
                                for idx, source in enumerate(message["source_info"][:3], 1):
                                    confidence = source.get("confidence_score", 0)
                                    filename = source.get("filename", "Unknown")
                                    chunks = source.get("chunks", [])
                                    
                                    if confidence >= 70:
                                        color = "🟢"
                                    elif confidence >= 50:
                                        color = "🟡"
                                    else:
                                        color = "🔴"
                                    
                                    st.markdown(
                                        f"### {idx}. {filename}\n"
                                        f"{color} **Confidence:** {confidence}%"
                                    )
                                    st.caption(f"Document ID: `{source.get('document_id', 'Unknown')}`")
                                    
                                    # Display chunks for this source
                                    if chunks:
                                        st.markdown("**Relevant Chunks:**")
                                        for chunk_idx, chunk in enumerate(chunks, 1):
                                            chunk_text = chunk.get("text", "")
                                            chunk_similarity = chunk.get("similarity", 0.0)
                                            chunk_similarity_pct = round(chunk_similarity * 100, 2)
                                            
                                            with st.expander(f"Chunk {chunk_idx} (Similarity: {chunk_similarity_pct}%)", expanded=False):
                                                st.markdown(f"**Similarity:** {chunk_similarity_pct}%")
                                                st.markdown(f"**Chunk ID:** `{chunk.get('chunk_id', 'Unknown')}`")
                                                st.markdown("**Content:**")
                                                st.text(chunk_text)
                                        
                                        st.divider()
                        elif "sources" in message and message["sources"]:
                            with st.expander("📚 Sources"):
                                for source_id in message["sources"]:
                                    st.code(source_id, language=None)
        
        # Chat input
        user_question = st.chat_input("Ask a question about your documents...")
        
        if user_question:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })
            
            # Display user message
            with st.chat_message("user"):
                st.write(user_question)
            
            # Get answer from API
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = ask_question(
                        user_question,
                        st.session_state.conversation_id
                    )
                    
                    if response:
                        # Update conversation ID
                        if not st.session_state.conversation_id:
                            st.session_state.conversation_id = response["conversation_id"]
                        
                        # Display answer
                        st.write(response["answer"])
                        
                        # Display sources with confidence scores and chunks (top 3)
                        if response.get("source_info"):
                            with st.expander("📚 Top Sources", expanded=True):
                                for idx, source in enumerate(response["source_info"][:3], 1):
                                    # Display filename and confidence score
                                    confidence = source.get("confidence_score", 0)
                                    filename = source.get("filename", "Unknown")
                                    chunks = source.get("chunks", [])
                                    
                                    # Color code confidence: green (high), yellow (medium), red (low)
                                    if confidence >= 70:
                                        color = "🟢"
                                    elif confidence >= 50:
                                        color = "🟡"
                                    else:
                                        color = "🔴"
                                    
                                    st.markdown(
                                        f"### {idx}. {filename}\n"
                                        f"{color} **Confidence:** {confidence}%"
                                    )
                                    st.caption(f"Document ID: `{source.get('document_id', 'Unknown')}`")
                                    
                                    # Display chunks for this source
                                    if chunks:
                                        st.markdown("**Relevant Chunks:**")
                                        for chunk_idx, chunk in enumerate(chunks, 1):
                                            chunk_text = chunk.get("text", "")
                                            chunk_similarity = chunk.get("similarity", 0.0)
                                            chunk_similarity_pct = round(chunk_similarity * 100, 2)
                                            
                                            with st.expander(f"Chunk {chunk_idx} (Similarity: {chunk_similarity_pct}%)", expanded=False):
                                                st.markdown(f"**Similarity:** {chunk_similarity_pct}%")
                                                st.markdown(f"**Chunk ID:** `{chunk.get('chunk_id', 'Unknown')}`")
                                                st.markdown("**Content:**")
                                                st.text(chunk_text)
                                        
                                        st.divider()
                                    else:
                                        st.info("No chunks available for this source")
                                        st.divider()
                        
                        # Display relevant chunks count
                        if response.get("relevant_chunks"):
                            st.caption(f"Retrieved {len(response['relevant_chunks'])} relevant chunks")
                        
                        # Add assistant message to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": response["answer"],
                            "sources": response.get("sources", []),
                            "source_info": response.get("source_info", [])
                        })
                    else:
                        st.error("Failed to get an answer. Please try again.")
            
            # Rerun to update UI
            st.rerun()
    
    with tab2:
        st.header("About")
        st.markdown("""
        ### Simple Local RAG System
        
        This application provides a Retrieval-Augmented Generation (RAG) system that allows you to:
        
        1. **Upload PDF documents** - Process and index documents in a FAISS vector database
        2. **Ask questions** - Get AI-powered answers based on your documents
        3. **Maintain conversations** - The system remembers conversation context for follow-up questions
        
        #### Architecture
        
        - **Backend**: FastAPI REST API
        - **Vector Database**: FAISS for efficient similarity search
        - **Embeddings**: OpenAI text-embedding-3-small
        - **LLM**: OpenAI GPT-4o-mini for answer generation
        - **Frontend**: Streamlit web interface
        - **MCP Server**: Model Context Protocol server for external integrations
        
        #### Features
        
        - Persistent storage of document indices
        - Conversation memory for context-aware responses
        - Multi-document querying
        - Source attribution for answers
        
        #### Configuration
        
        Make sure to set your `OPENAI_API_KEY` in the `.env` file and configure the `API_BASE_URL` if running the backend on a different port.
        """)


if __name__ == "__main__":
    main()

