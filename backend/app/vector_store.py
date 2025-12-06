"""
FAISS vector store for efficient similarity search.
Manages document embeddings, indexing, and retrieval operations.
"""
import os
import json
import pickle
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path


class VectorStore:
    """Manages FAISS vector database for document embeddings."""
    
    def __init__(self, data_dir: str = "data", embedding_dim: int = 1536):
        """
        Initialize the vector store.
        
        Args:
            data_dir: Directory to store FAISS index and metadata
            embedding_dim: Dimension of embedding vectors (1536 for OpenAI text-embedding-3-small)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        self.embedding_dim = embedding_dim
        self.index_path = self.data_dir / "faiss_index.index"
        self.metadata_path = self.data_dir / "metadata.json"
        self.chunks_path = self.data_dir / "chunks.pkl"
        
        # Initialize FAISS index (L2 distance for cosine similarity after normalization)
        self.index = faiss.IndexFlatL2(embedding_dim)
        
        # Store chunk metadata (maps chunk index to chunk info)
        self.chunk_metadata: List[Dict[str, Any]] = []
        
        # Store document metadata
        self.documents: Dict[str, Dict[str, Any]] = {}
        
        # Load existing index if available
        self._load_index()
    
    def _load_index(self):
        """Load existing FAISS index and metadata from disk."""
        if self.index_path.exists() and self.metadata_path.exists():
            try:
                # Load FAISS index
                self.index = faiss.read_index(str(self.index_path))
                
                # Load document metadata
                with open(self.metadata_path, 'r') as f:
                    self.documents = json.load(f)
                    # Convert datetime strings back to datetime objects for internal use
                    for doc_id, doc_info in self.documents.items():
                        doc_info['uploaded_at'] = datetime.fromisoformat(doc_info['uploaded_at'])
                
                # Load chunk metadata
                if self.chunks_path.exists():
                    with open(self.chunks_path, 'rb') as f:
                        self.chunk_metadata = pickle.load(f)
                
                print(f"Loaded {len(self.documents)} documents and {self.index.ntotal} chunks from disk")
            except Exception as e:
                print(f"Error loading index: {e}. Starting with empty index.")
    
    def _save_index(self):
        """Save FAISS index and metadata to disk."""
        try:
            # Save FAISS index
            faiss.write_index(self.index, str(self.index_path))
            
            # Convert datetime objects to strings for JSON serialization
            documents_serializable = {}
            for doc_id, doc_info in self.documents.items():
                doc_copy = doc_info.copy()
                doc_copy['uploaded_at'] = doc_info['uploaded_at'].isoformat()
                documents_serializable[doc_id] = doc_copy
            
            # Save document metadata
            with open(self.metadata_path, 'w') as f:
                json.dump(documents_serializable, f, indent=2)
            
            # Save chunk metadata
            with open(self.chunks_path, 'wb') as f:
                pickle.dump(self.chunk_metadata, f)
            
            print(f"Saved index with {len(self.documents)} documents and {self.index.ntotal} chunks")
        except Exception as e:
            print(f"Error saving index: {e}")
    
    def add_embeddings(self, embeddings: np.ndarray, chunks: List[Dict[str, Any]], document_info: Dict[str, Any]):
        """
        Add document embeddings to the vector store.
        
        Args:
            embeddings: Numpy array of embedding vectors (n_chunks, embedding_dim)
            chunks: List of chunk metadata dictionaries
            document_info: Document metadata (id, filename, description, etc.)
        """
        # Ensure embeddings are float32 for FAISS
        embeddings = embeddings.astype('float32')
        
        # Normalize embeddings for cosine similarity (L2 normalization)
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to FAISS index
        self.index.add(embeddings)
        
        # Store chunk metadata
        start_idx = len(self.chunk_metadata)
        for i, chunk in enumerate(chunks):
            chunk['faiss_index'] = start_idx + i
            self.chunk_metadata.append(chunk)
        
        # Store document metadata
        document_info['chunk_count'] = len(chunks)
        document_info['uploaded_at'] = datetime.now()
        self.documents[document_info['document_id']] = document_info
        
        # Save to disk
        self._save_index()
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar chunks using cosine similarity.
        
        Args:
            query_embedding: Query embedding vector (1, embedding_dim)
            top_k: Number of top results to return
            
        Returns:
            List of chunk dictionaries with similarity scores
        """
        if self.index.ntotal == 0:
            return []
        
        # Ensure query embedding is float32 and normalized
        query_embedding = query_embedding.astype('float32')
        query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)
        
        # Search in FAISS index
        distances, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        # Retrieve chunk metadata for results
        results = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.chunk_metadata):
                chunk = self.chunk_metadata[idx].copy()
                # Convert L2 distance to similarity score (1 - normalized distance)
                # Since vectors are normalized, L2 distance range is [0, 2]
                similarity = 1 - (distance / 2.0)
                chunk['similarity'] = float(similarity)
                chunk['distance'] = float(distance)
                results.append(chunk)
        
        return results
    
    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Get document metadata by ID."""
        return self.documents.get(document_id)
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """Get list of all indexed documents."""
        return list(self.documents.values())
    
    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document and its chunks from the index.
        Note: FAISS doesn't support deletion efficiently, so this is a simplified version.
        In production, you might want to rebuild the index or use a different approach.
        """
        if document_id not in self.documents:
            return False
        
        # Remove document metadata
        del self.documents[document_id]
        
        # Remove chunks (simplified - in production, rebuild index)
        # For now, we'll just mark them in metadata
        self.chunk_metadata = [
            chunk for chunk in self.chunk_metadata 
            if chunk.get('document_id') != document_id
        ]
        
        self._save_index()
        return True

