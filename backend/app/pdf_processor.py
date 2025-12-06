"""
PDF processing module for extracting text and creating chunks.
Handles PDF file reading, text extraction, and intelligent chunking.
"""
import os
from typing import List, Dict, Any
from PyPDF2 import PdfReader
import uuid
from datetime import datetime


class PDFProcessor:
    """Processes PDF files and splits them into chunks for indexing."""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the PDF processor.
        
        Args:
            chunk_size: Number of characters per chunk
            chunk_overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text(self, pdf_path: str) -> str:
        """
        Extract all text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text as a single string
        """
        reader = PdfReader(pdf_path)
        text = ""
        
        # Extract text from each page
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        return text.strip()
    
    def chunk_text(self, text: str, document_id: str, filename: str) -> List[Dict[str, Any]]:
        """
        Split text into overlapping chunks for better context preservation.
        
        Args:
            text: The full text to chunk
            document_id: Unique identifier for the document
            filename: Original filename
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        chunks = []
        
        # If text is shorter than chunk size, return as single chunk
        if len(text) <= self.chunk_size:
            chunk_id = f"{document_id}_chunk_0"
            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "document_id": document_id,
                "filename": filename,
                "chunk_index": 0,
                "start_char": 0,
                "end_char": len(text)
            })
            return chunks
        
        # Split into overlapping chunks
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # Extract chunk
            chunk_text = text[start:end]
            
            # Create chunk metadata
            chunk_id = f"{document_id}_chunk_{chunk_index}"
            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "document_id": document_id,
                "filename": filename,
                "chunk_index": chunk_index,
                "start_char": start,
                "end_char": min(end, len(text))
            })
            
            # Move start position (with overlap)
            start += self.chunk_size - self.chunk_overlap
            chunk_index += 1
        
        return chunks
    
    def process_pdf(self, pdf_path: str, filename: str) -> tuple[str, List[Dict[str, Any]]]:
        """
        Complete PDF processing pipeline: extract text and create chunks.
        
        Args:
            pdf_path: Path to the PDF file
            filename: Original filename
            
        Returns:
            Tuple of (document_id, chunks)
        """
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Extract text from PDF
        text = self.extract_text(pdf_path)
        
        if not text.strip():
            raise ValueError(f"No text could be extracted from {filename}")
        
        # Create chunks
        chunks = self.chunk_text(text, document_id, filename)
        
        return document_id, chunks

