"""
FastAPI application for the RAG system.
Provides REST API endpoints for document upload, listing, and querying.
"""
import os
import shutil
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import uuid
from datetime import datetime

from app.models import (
    DocumentInfo, DocumentListResponse, UploadResponse,
    QueryRequest, QueryResponse, SourceInfo, ChunkInfo, Message, ConversationHistory
)
from app.pdf_processor import PDFProcessor
from app.vector_store import VectorStore
from app.rag import RAGSystem

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Simple Local RAG API",
    description="Multi-modal RAG system with FAISS vector database",
    version="1.0.0"
)

# Configure CORS to allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize core components
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

uploads_dir = data_dir / "uploads"
uploads_dir.mkdir(exist_ok=True)

vector_store = VectorStore(data_dir=str(data_dir))
pdf_processor = PDFProcessor()
rag_system = RAGSystem(vector_store)


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "RAG API is running"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF document, process it, and add it to the vector store.
    
    Args:
        file: PDF file to upload
        
    Returns:
        UploadResponse with document ID and processing status
    """
    # Validate file type
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Save uploaded file temporarily
        file_id = str(uuid.uuid4())
        file_path = uploads_dir / f"{file_id}_{file.filename}"
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process PDF: extract text and create chunks
        document_id, chunks = pdf_processor.process_pdf(str(file_path), file.filename)
        
        # Generate embeddings for all chunks
        embeddings = []
        for chunk in chunks:
            embedding = rag_system.get_embedding(chunk["text"])
            embeddings.append(embedding)
        
        # Convert to numpy array
        import numpy as np
        embeddings_array = np.array(embeddings)
        
        # Create document info
        # Generate a simple description from the first chunk
        description = chunks[0]["text"][:200] + "..." if len(chunks[0]["text"]) > 200 else chunks[0]["text"]
        
        document_info = {
            "document_id": document_id,
            "filename": file.filename,
            "description": description
        }
        
        # Add to vector store
        vector_store.add_embeddings(embeddings_array, chunks, document_info)
        
        # Clean up temporary file
        file_path.unlink()
        
        return UploadResponse(
            document_id=document_id,
            filename=file.filename,
            message="Document uploaded and indexed successfully",
            chunk_count=len(chunks)
        )
    
    except Exception as e:
        # Clean up on error
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    """
    List all indexed documents with their metadata.
    
    Returns:
        DocumentListResponse with list of all documents
    """
    documents_data = vector_store.list_documents()
    
    # Convert to DocumentInfo models
    documents = []
    for doc in documents_data:
        # Convert datetime to ISO format string for API response
        uploaded_at = doc.get('uploaded_at')
        if isinstance(uploaded_at, datetime):
            uploaded_at_str = uploaded_at.isoformat()
        else:
            uploaded_at_str = uploaded_at
        
        documents.append(DocumentInfo(
            document_id=doc['document_id'],
            filename=doc['filename'],
            description=doc.get('description', 'No description'),
            uploaded_at=uploaded_at,
            chunk_count=doc.get('chunk_count', 0)
        ))
    
    return DocumentListResponse(
        documents=documents,
        total_count=len(documents)
    )


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question and get an answer based on indexed documents.
    Supports conversation context through conversation_id.
    
    Args:
        request: QueryRequest with question and optional conversation_id
        
    Returns:
        QueryResponse with answer, conversation_id, and relevant chunks
    """
    try:
        # Use RAG system to generate answer
        result = rag_system.ask(
            question=request.question,
            conversation_id=request.conversation_id,
            top_k=request.top_k
        )
        
        # Format relevant chunks for response (exclude internal FAISS index)
        # NOTE: result["relevant_chunks"] is already sorted by FAISS by similarity (highest first)
        # We preserve this global ranking order
        relevant_chunks = [
            {
                "chunk_id": chunk.get("chunk_id"),
                "text": chunk.get("text", "")[:500],  # Truncate for response
                "filename": chunk.get("filename"),
                "similarity": chunk.get("similarity", 0.0),
                "document_id": chunk.get("document_id"),
                "global_rank": idx  # Preserve original global ranking from FAISS
            }
            for idx, chunk in enumerate(result["relevant_chunks"])
        ]
        
        # Build source information with filenames and confidence scores
        # Group chunks by document while preserving global ranking order
        # Confidence Calculation:
        # 1. FAISS returns L2 distance between normalized vectors (range: 0-2)
        # 2. Similarity = 1 - (distance / 2.0), so similarity ranges from 0 to 1
        # 3. For each document, we calculate average similarity across all its chunks
        # 4. Convert to percentage: confidence_score = average_similarity * 100
        source_confidence = {}  # document_id -> (filename, chunks_list, stats)
        
        # Process chunks in their original global order from FAISS (already sorted by similarity)
        for chunk in result["relevant_chunks"]:
            doc_id = chunk.get("document_id")
            filename = chunk.get("filename", "Unknown")
            similarity = chunk.get("similarity", 0.0)
            
            if doc_id:
                if doc_id not in source_confidence:
                    source_confidence[doc_id] = {
                        "filename": filename,
                        "chunks": [],
                        "total_similarity": 0.0
                    }
                # Store chunk information - maintain original order (already sorted by FAISS)
                source_confidence[doc_id]["chunks"].append({
                    "chunk_id": chunk.get("chunk_id", ""),
                    "text": chunk.get("text", ""),
                    "similarity": similarity,
                    "chunk_index": chunk.get("chunk_index", 0),
                    "global_rank": len(source_confidence[doc_id]["chunks"])  # Track order within document
                })
                source_confidence[doc_id]["total_similarity"] += similarity
        
        # Create source_info list with average confidence scores and chunks
        # IMPORTANT: Sort chunks by similarity within each document to ensure highest similarity chunks appear first
        source_info_list = []
        for doc_id, info in source_confidence.items():
            chunks_list = info["chunks"]
            chunks_count = len(chunks_list)
            avg_confidence = info["total_similarity"] / chunks_count if chunks_count > 0 else 0.0
            
            # Sort chunks by similarity (highest first) to ensure correct ranking within each document
            # This is important because chunks from the same document might appear at different
            # positions in the global FAISS results, but we want them sorted by similarity
            sorted_chunks = sorted(chunks_list, key=lambda x: x["similarity"], reverse=True)
            
            # Create ChunkInfo objects in sorted order (highest similarity first)
            chunk_infos = [
                ChunkInfo(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"][:1000],  # Limit text length for response
                    similarity=round(chunk["similarity"], 4),
                    chunk_index=chunk["chunk_index"]
                )
                for chunk in sorted_chunks  # Sort by similarity, highest first
            ]
            
            source_info_list.append(SourceInfo(
                document_id=doc_id,
                filename=info["filename"],
                confidence_score=round(avg_confidence * 100, 2),  # Convert to percentage
                chunks=chunk_infos
            ))
        
        # Sort documents by their best chunk's similarity (not average) to prioritize documents with highest-scoring chunks
        # This ensures documents with the most relevant chunks appear first
        source_info_list.sort(
            key=lambda x: max([c.similarity for c in x.chunks], default=0.0), 
            reverse=True
        )
        top_sources = source_info_list[:3]
        
        return QueryResponse(
            answer=result["answer"],
            conversation_id=result["conversation_id"],
            relevant_chunks=relevant_chunks,
            sources=result["sources"],  # Keep for backward compatibility
            source_info=top_sources
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.get("/conversation/{conversation_id}", response_model=ConversationHistory)
async def get_conversation(conversation_id: str):
    """
    Get full conversation history for a given conversation ID.
    
    Args:
        conversation_id: Unique conversation identifier
        
    Returns:
        ConversationHistory with all messages in the conversation
    """
    messages = rag_system.get_conversation_history(conversation_id)
    
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    # Convert to Message models
    message_models = [
        Message(
            role=msg["role"],
            content=msg["content"],
            timestamp=datetime.now()  # In production, store actual timestamps
        )
        for msg in messages
    ]
    
    return ConversationHistory(
        conversation_id=conversation_id,
        messages=message_models,
        created_at=datetime.now(),  # In production, store actual creation time
        last_updated=datetime.now()
    )


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    
    uvicorn.run(app, host=host, port=port)

