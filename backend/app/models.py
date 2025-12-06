"""
Pydantic models for request and response validation.
These models define the structure of data exchanged between the API and clients.
"""
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import datetime


class DocumentInfo(BaseModel):
    """Information about an indexed document."""
    document_id: str
    filename: str
    description: str
    uploaded_at: datetime
    chunk_count: int


class DocumentListResponse(BaseModel):
    """Response containing list of all indexed documents."""
    documents: List[DocumentInfo]
    total_count: int


class UploadResponse(BaseModel):
    """Response after successful document upload and indexing."""
    document_id: str
    filename: str
    message: str
    chunk_count: int


class QueryRequest(BaseModel):
    """Request model for asking questions."""
    question: str
    conversation_id: Optional[str] = None  # For maintaining conversation context
    top_k: int = 5  # Number of relevant chunks to retrieve


class Message(BaseModel):
    """Represents a single message in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime


class ChunkInfo(BaseModel):
    """Information about a document chunk."""
    chunk_id: str
    text: str
    similarity: float  # Similarity score (0-1)
    chunk_index: int


class SourceInfo(BaseModel):
    """Information about a source document."""
    document_id: str
    filename: str
    confidence_score: float  # Average similarity score as percentage (0-100)
    chunks: List[ChunkInfo]  # Top chunks from this document


class QueryResponse(BaseModel):
    """Response containing the answer and relevant context."""
    answer: str
    conversation_id: str  # Returns conversation ID for context management
    relevant_chunks: List[Dict[str, Any]]  # Retrieved document chunks with metadata
    sources: List[str]  # Source document IDs used in the answer (deprecated, use source_info)
    source_info: Optional[List[SourceInfo]] = []  # Top 3 source documents with filenames and confidence scores


class ConversationHistory(BaseModel):
    """Full conversation history for a session."""
    conversation_id: str
    messages: List[Message]
    created_at: datetime
    last_updated: datetime

