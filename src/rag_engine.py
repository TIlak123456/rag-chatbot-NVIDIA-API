import os
from typing import List, Dict, Any, Optional
import httpx
from openai import OpenAI
from dotenv import load_dotenv

from .vector_store import VectorStore

load_dotenv()


class RAGEngine:
    """RAG engine that combines retrieval with NVIDIA Llama 4 Scout for answer generation."""
    
    SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
    
Instructions:
- Answer questions using ONLY the information from the provided context
- If the context doesn't contain enough information to answer, say so clearly
- Be concise and direct in your responses
- If you quote from the context, indicate the source when available
- Do not make up information that isn't in the context"""
    
    def __init__(self, vector_store: Optional[VectorStore] = None):
        api_key = os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY environment variable is not set")
        
        http_client = httpx.Client(verify=False)
        self.client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=api_key,
            http_client=http_client
        )
        self.model = "meta/llama-3.1-8b-instruct"
        self.vector_store = vector_store or VectorStore()
        self.conversation_history: List[Dict[str, str]] = []
    
    def _format_context(self, search_results: List[Dict[str, Any]]) -> str:
        """Format search results into a context string."""
        if not search_results:
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(search_results, 1):
            source = result.get('metadata', {}).get('source', 'Unknown')
            content = result.get('content', '')
            context_parts.append(f"[Source {i}: {source}]\n{content}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def query(self, question: str, n_results: int = 5) -> Dict[str, Any]:
        """Query the RAG system with a question."""
        search_results = self.vector_store.search(question, n_results=n_results)
        
        context = self._format_context(search_results)
        
        user_message = f"""Context from documents:
{context}

Question: {question}

Please answer the question based on the context provided above."""
        
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}] + self.conversation_history
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=1024,
            temperature=0.7
        )
        
        assistant_message = response.choices[0].message.content
        
        self.conversation_history.append({
            "role": "assistant",
            "content": assistant_message
        })
        
        sources = [
            result.get('metadata', {}).get('source', 'Unknown')
            for result in search_results
        ]
        
        return {
            "answer": assistant_message,
            "sources": sources,
            "context_used": len(search_results)
        }
    
    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_document_count(self) -> int:
        """Get the number of indexed documents."""
        return self.vector_store.get_document_count()
