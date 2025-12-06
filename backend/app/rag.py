"""
RAG (Retrieval-Augmented Generation) module.
Handles question answering by retrieving relevant context and generating answers.
"""
import os
from typing import List, Dict, Any, Optional
from openai import OpenAI
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class RAGSystem:
    """Retrieval-Augmented Generation system for question answering."""
    
    def __init__(self, vector_store, embedding_model: str = "text-embedding-3-small", 
                 llm_model: str = "gpt-4o-mini"):
        """
        Initialize the RAG system.
        
        Args:
            vector_store: VectorStore instance for document retrieval
            embedding_model: OpenAI embedding model name
            llm_model: OpenAI LLM model for answer generation
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        
        # Store conversation histories (in-memory, can be persisted to DB)
        self.conversations: Dict[str, List[Dict[str, str]]] = {}
    
    def get_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for text using OpenAI API.
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding vector
        """
        response = self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return np.array(response.data[0].embedding)
    
    def retrieve_context(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve relevant document chunks for a question.
        
        Args:
            question: User's question
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            List of relevant chunks with metadata
        """
        # Generate embedding for the question
        question_embedding = self.get_embedding(question)
        
        # Search for similar chunks
        results = self.vector_store.search(question_embedding, top_k=top_k)
        
        return results
    
    def get_conversation_history(self, conversation_id: Optional[str]) -> List[Dict[str, str]]:
        """
        Get conversation history for context in follow-up questions.
        
        Args:
            conversation_id: Unique conversation identifier
            
        Returns:
            List of previous messages in the conversation
        """
        if not conversation_id or conversation_id not in self.conversations:
            return []
        
        return self.conversations[conversation_id]
    
    def add_to_conversation(self, conversation_id: str, role: str, content: str):
        """
        Add a message to conversation history.
        
        Args:
            conversation_id: Unique conversation identifier
            role: Message role ("user" or "assistant")
            content: Message content
        """
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        
        self.conversations[conversation_id].append({
            "role": role,
            "content": content
        })
        
        # Limit conversation history to last 10 exchanges (20 messages) to avoid token limits
        if len(self.conversations[conversation_id]) > 20:
            self.conversations[conversation_id] = self.conversations[conversation_id][-20:]
    
    def generate_answer(self, question: str, context_chunks: List[Dict[str, Any]], 
                       conversation_id: Optional[str] = None) -> str:
        """
        Generate answer using retrieved context and conversation history.
        
        Args:
            question: User's question
            context_chunks: Retrieved relevant document chunks
            conversation_id: Optional conversation ID for context
            
        Returns:
            Generated answer
        """
        # Build context from retrieved chunks
        context_text = "\n\n---\n\n".join([
            f"Document: {chunk.get('filename', 'Unknown')}\n"
            f"Chunk {chunk.get('chunk_index', 0)}:\n{chunk.get('text', '')}"
            for chunk in context_chunks
        ])
        
        # Get conversation history for context
        conversation_history = self.get_conversation_history(conversation_id)
        
        # Build system prompt
        system_prompt = """You are a helpful assistant that answers questions based on the provided document context.
Use only the information from the context to answer questions. If the answer cannot be found in the context, 
say so explicitly. Be concise and accurate. If this is a follow-up question, use the conversation history for context."""
        
        # Build messages for OpenAI API
        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history (except the last user message if it's the current question)
        for msg in conversation_history:
            messages.append(msg)
        
        # Add current context and question
        user_message = f"""Context from documents:
{context_text}

Question: {question}

Answer based on the context provided above. If the context doesn't contain the answer, say so."""
        
        messages.append({"role": "user", "content": user_message})
        
        # Generate answer using OpenAI
        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )
        
        answer = response.choices[0].message.content
        
        # Add to conversation history
        if conversation_id:
            self.add_to_conversation(conversation_id, "user", question)
            self.add_to_conversation(conversation_id, "assistant", answer)
        
        return answer
    
    def ask(self, question: str, conversation_id: Optional[str] = None, top_k: int = 5) -> Dict[str, Any]:
        """
        Complete RAG pipeline: retrieve context and generate answer.
        
        Args:
            question: User's question
            conversation_id: Optional conversation ID for maintaining context
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary containing answer, conversation_id, and relevant chunks
        """
        # Generate conversation ID if not provided
        if not conversation_id:
            import uuid
            conversation_id = str(uuid.uuid4())
        
        # Retrieve relevant context
        relevant_chunks = self.retrieve_context(question, top_k=top_k)
        
        if not relevant_chunks:
            return {
                "answer": "I couldn't find any relevant documents in the knowledge base. Please upload some documents first.",
                "conversation_id": conversation_id,
                "relevant_chunks": [],
                "sources": []
            }
        
        # Generate answer
        answer = self.generate_answer(question, relevant_chunks, conversation_id)
        
        # Extract unique source document IDs
        sources = list(set([
            chunk.get('document_id') 
            for chunk in relevant_chunks 
            if chunk.get('document_id')
        ]))
        
        return {
            "answer": answer,
            "conversation_id": conversation_id,
            "relevant_chunks": relevant_chunks,
            "sources": sources
        }

