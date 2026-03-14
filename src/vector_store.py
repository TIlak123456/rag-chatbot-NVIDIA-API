import os
import ssl
from typing import List, Dict, Any, Optional
import chromadb
import httpx
from openai import OpenAI
from dotenv import load_dotenv

from .document_loader import Document

load_dotenv()


class VectorStore:
    """Vector store using ChromaDB and NVIDIA embeddings."""
    
    def __init__(self, persist_directory: str = "chroma_db", collection_name: str = "documents"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        api_key = os.getenv("NVIDIA_API_KEY")
        if api_key:
            http_client = httpx.Client(verify=False)
            self.embedding_client = OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=api_key,
                http_client=http_client
            )
            self.embedding_model = "nvidia/nv-embedqa-e5-v5"
        else:
            self.embedding_client = None
            self.embedding_model = None
        
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store."""
        if not documents:
            return
        
        contents = [doc.content for doc in documents]
        embeddings = self._get_embeddings(contents)
        
        existing_count = self.collection.count()
        ids = [f"doc_{existing_count + i}" for i in range(len(documents))]
        
        metadatas = [doc.metadata for doc in documents]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas
        )
        
        print(f"Added {len(documents)} documents to the vector store.")
    
    def search(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        query_embedding = self._get_embeddings([query])
        
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        search_results = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                search_results.append({
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None
                })
        
        return search_results
    
    def get_document_count(self) -> int:
        """Get the number of documents in the store."""
        return self.collection.count()
    
    def clear(self) -> None:
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("Vector store cleared.")
    
    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using NVIDIA API."""
        if not self.embedding_client:
            raise ValueError("NVIDIA_API_KEY not set - cannot generate embeddings")
        
        embeddings = []
        for text in texts:
            text = text[:8000] if len(text) > 8000 else text
            
            response = self.embedding_client.embeddings.create(
                input=[text],
                model=self.embedding_model,
                encoding_format="float",
                extra_body={"input_type": "query", "truncate": "END"}
            )
            embeddings.append(response.data[0].embedding)
        
        return embeddings
