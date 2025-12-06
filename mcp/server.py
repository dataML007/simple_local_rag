"""
MCP (Model Context Protocol) Server implementation.
Exposes RAG functionality as MCP tools for other applications to use.
"""
import os
import sys
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv
import httpx
import base64

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.vector_store import VectorStore
from app.pdf_processor import PDFProcessor
from app.rag import RAGSystem

# Load environment variables
load_dotenv()


class MCPServer:
    """
    MCP Server that exposes RAG functionality as tools.
    Implements the three required MCP tools:
    1. list_documents - List indexed documents
    2. upload_document - Upload and index a new document
    3. ask_question - Ask questions about documents
    """
    
    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize the MCP server with RAG components.
        
        Args:
            data_dir: Directory for storing data and indices (defaults to backend/data)
        """
        if data_dir is None:
            # Use backend data directory to match where the backend server stores data
            project_root = Path(__file__).parent.parent
            data_dir = str(project_root / "backend" / "data")
        
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Initialize core components
        self.vector_store = VectorStore(data_dir=str(data_dir))
        self.pdf_processor = PDFProcessor()
        self.rag_system = RAGSystem(self.vector_store)
        
        # Store uploads directory
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(exist_ok=True)
    
    def list_documents(self) -> dict[str, Any]:
        """
        MCP Tool: List all indexed documents with descriptions.
        
        Returns:
            Dictionary with list of documents and their metadata
        """
        documents = self.vector_store.list_documents()
        
        # Format documents for MCP response
        formatted_docs = []
        for doc in documents:
            uploaded_at = doc.get('uploaded_at')
            if hasattr(uploaded_at, 'isoformat'):
                uploaded_at_str = uploaded_at.isoformat()
            else:
                uploaded_at_str = str(uploaded_at)
            
            formatted_docs.append({
                "document_id": doc['document_id'],
                "filename": doc['filename'],
                "description": doc.get('description', 'No description'),
                "uploaded_at": uploaded_at_str,
                "chunk_count": doc.get('chunk_count', 0)
            })
        
        return {
            "documents": formatted_docs,
            "total_count": len(formatted_docs)
        }
    
    def upload_document(self, file_path: str, filename: Optional[str] = None) -> dict[str, Any]:
        """
        MCP Tool: Upload and index a new document.
        
        Args:
            file_path: Path to the PDF file (can be local path or base64 encoded data)
            filename: Optional filename (if file_path is base64 data)
            
        Returns:
            Dictionary with upload status and document ID
        """
        import uuid
        import shutil
        import numpy as np
        
        try:
            # Handle base64 encoded file data
            if file_path.startswith('data:') or ',' in file_path:
                # Extract base64 data
                if ',' in file_path:
                    header, encoded = file_path.split(',', 1)
                else:
                    encoded = file_path
                
                # Decode base64
                file_data = base64.b64decode(encoded)
                
                # Generate filename if not provided
                if not filename:
                    filename = f"uploaded_{uuid.uuid4().hex[:8]}.pdf"
                
                # Save to temporary location
                file_id = str(uuid.uuid4())
                temp_path = self.uploads_dir / f"{file_id}_{filename}"
                with open(temp_path, "wb") as f:
                    f.write(file_data)
                
                pdf_path = str(temp_path)
            else:
                # Local file path
                pdf_path = file_path
                if not filename:
                    filename = Path(file_path).name
            
            # Validate PDF
            if not filename.endswith('.pdf'):
                return {
                    "success": False,
                    "error": "Only PDF files are supported"
                }
            
            # Process PDF: extract text and create chunks
            document_id, chunks = self.pdf_processor.process_pdf(pdf_path, filename)
            
            # Generate embeddings for all chunks
            embeddings = []
            for chunk in chunks:
                embedding = self.rag_system.get_embedding(chunk["text"])
                embeddings.append(embedding)
            
            # Convert to numpy array
            embeddings_array = np.array(embeddings)
            
            # Create document info
            description = chunks[0]["text"][:200] + "..." if len(chunks[0]["text"]) > 200 else chunks[0]["text"]
            
            document_info = {
                "document_id": document_id,
                "filename": filename,
                "description": description
            }
            
            # Add to vector store
            self.vector_store.add_embeddings(embeddings_array, chunks, document_info)
            
            # Clean up temporary file if it was created
            if 'temp_path' in locals() and Path(pdf_path).exists():
                Path(pdf_path).unlink()
            
            return {
                "success": True,
                "document_id": document_id,
                "filename": filename,
                "message": "Document uploaded and indexed successfully",
                "chunk_count": len(chunks)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Error processing document: {str(e)}"
            }
    
    def ask_question(self, question: str, conversation_id: Optional[str] = None, 
                    top_k: int = 5) -> dict[str, Any]:
        """
        MCP Tool: Ask a question about indexed documents.
        Maintains conversation context through conversation_id.
        
        Args:
            question: The question to ask
            conversation_id: Optional conversation ID for maintaining context
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer, conversation_id, and relevant information
        """
        try:
            # Use RAG system to generate answer
            result = self.rag_system.ask(
                question=question,
                conversation_id=conversation_id,
                top_k=top_k
            )
            
            # Format response for MCP
            return {
                "success": True,
                "answer": result["answer"],
                "conversation_id": result["conversation_id"],
                "sources": result["sources"],
                "relevant_chunks_count": len(result["relevant_chunks"])
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Error processing question: {str(e)}"
            }
    
    def get_tools(self) -> list[dict[str, Any]]:
        """
        Return MCP tool definitions.
        This defines the available tools for MCP clients.
        
        Returns:
            List of tool definitions
        """
        return [
            {
                "name": "list_documents",
                "description": "List all documents that are indexed in the RAG system along with their descriptions",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            },
            {
                "name": "upload_document",
                "description": "Upload a new PDF document and index it in the vector database",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the PDF file (local path or base64 encoded data URL)"
                        },
                        "filename": {
                            "type": "string",
                            "description": "Optional filename for the document"
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "ask_question",
                "description": "Ask a question about the indexed documents. Supports conversation context through conversation_id",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The question to ask about the documents"
                        },
                        "conversation_id": {
                            "type": "string",
                            "description": "Optional conversation ID for maintaining context across multiple questions"
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of relevant chunks to retrieve (default: 5)",
                            "default": 5
                        }
                    },
                    "required": ["question"]
                }
            }
        ]
    
    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """
        Execute an MCP tool by name with provided arguments.
        
        Args:
            tool_name: Name of the tool to call
            arguments: Arguments for the tool
            
        Returns:
            Tool execution result
        """
        if tool_name == "list_documents":
            return self.list_documents()
        
        elif tool_name == "upload_document":
            file_path = arguments.get("file_path")
            filename = arguments.get("filename")
            return self.upload_document(file_path, filename)
        
        elif tool_name == "ask_question":
            question = arguments.get("question")
            conversation_id = arguments.get("conversation_id")
            top_k = arguments.get("top_k", 5)
            return self.ask_question(question, conversation_id, top_k)
        
        else:
            return {
                "success": False,
                "error": f"Unknown tool: {tool_name}"
            }


# Example usage: HTTP server for MCP
if __name__ == "__main__":
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn
    
    app = FastAPI(title="MCP RAG Server")
    server = MCPServer()
    
    class ToolCallRequest(BaseModel):
        tool: str
        arguments: dict[str, Any]
    
    @app.get("/tools")
    async def get_tools():
        """Get available MCP tools."""
        return {"tools": server.get_tools()}
    
    @app.post("/tools/call")
    async def call_tool(request: ToolCallRequest):
        """Call an MCP tool."""
        try:
            result = server.call_tool(request.tool, request.arguments)
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    port = int(os.getenv("MCP_SERVER_PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)

