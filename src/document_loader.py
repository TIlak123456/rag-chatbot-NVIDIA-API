import os
from pathlib import Path
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader


class Document:
    """Represents a document chunk with content and metadata."""
    
    def __init__(self, content: str, metadata: Dict[str, Any] = None):
        self.content = content
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"Document(content={self.content[:50]}..., metadata={self.metadata})"


class DocumentLoader:
    """Loads documents from various sources: PDF, text, markdown, and URLs."""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.md', '.markdown'}
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    def load_directory(self, directory_path: str) -> List[Document]:
        """Load all supported documents from a directory."""
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            raise ValueError(f"Directory does not exist: {directory_path}")
        
        for file_path in directory.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                docs = self.load_file(str(file_path))
                documents.extend(docs)
        
        return documents
    
    def load_file(self, file_path: str) -> List[Document]:
        """Load a single file and return document chunks."""
        path = Path(file_path)
        
        if not path.exists():
            raise ValueError(f"File does not exist: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension == '.pdf':
            content = self._load_pdf(file_path)
        elif extension in {'.txt', '.md', '.markdown'}:
            content = self._load_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {extension}")
        
        chunks = self._split_into_chunks(content)
        
        return [
            Document(
                content=chunk,
                metadata={
                    'source': file_path,
                    'filename': path.name,
                    'file_type': extension
                }
            )
            for chunk in chunks
        ]
    
    def load_url(self, url: str) -> List[Document]:
        """Load content from a URL."""
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
                tag.decompose()
            
            content = soup.get_text(separator='\n', strip=True)
            chunks = self._split_into_chunks(content)
            
            return [
                Document(
                    content=chunk,
                    metadata={
                        'source': url,
                        'file_type': 'url'
                    }
                )
                for chunk in chunks
            ]
        except Exception as e:
            raise ValueError(f"Failed to load URL {url}: {str(e)}")
    
    def _load_pdf(self, file_path: str) -> str:
        """Extract text from a PDF file."""
        reader = PdfReader(file_path)
        text_parts = []
        
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        
        return '\n'.join(text_parts)
    
    def _load_text(self, file_path: str) -> str:
        """Load content from a text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _split_into_chunks(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if not text or len(text) <= self.CHUNK_SIZE:
            return [text] if text else []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.CHUNK_SIZE
            
            if end < len(text):
                last_period = text.rfind('.', start, end)
                last_newline = text.rfind('\n', start, end)
                break_point = max(last_period, last_newline)
                
                if break_point > start:
                    end = break_point + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - self.CHUNK_OVERLAP
            if start < 0:
                start = 0
            if start >= len(text):
                break
        
        return chunks
