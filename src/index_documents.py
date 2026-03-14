"""Script to index documents into the vector store."""

import os
import sys
from pathlib import Path

from .document_loader import DocumentLoader
from .vector_store import VectorStore


def main():
    docs_dir = Path(__file__).parent.parent / "docs"
    
    if not docs_dir.exists():
        print(f"Creating docs directory: {docs_dir}")
        docs_dir.mkdir(parents=True)
        print("Please add your documents to the 'docs' folder and run this script again.")
        return
    
    files = list(docs_dir.rglob('*'))
    supported_files = [f for f in files if f.is_file() and f.suffix.lower() in DocumentLoader.SUPPORTED_EXTENSIONS]
    
    if not supported_files:
        print(f"No supported documents found in {docs_dir}")
        print(f"Supported formats: {', '.join(DocumentLoader.SUPPORTED_EXTENSIONS)}")
        print("Please add documents and run this script again.")
        return
    
    print(f"Found {len(supported_files)} documents to index:")
    for f in supported_files:
        print(f"  - {f.name}")
    
    loader = DocumentLoader()
    vector_store = VectorStore()
    
    print(f"\nCurrent documents in vector store: {vector_store.get_document_count()}")
    
    print("\nLoading and indexing documents...")
    documents = loader.load_directory(str(docs_dir))
    
    if documents:
        vector_store.add_documents(documents)
        print(f"\nTotal documents in vector store: {vector_store.get_document_count()}")
        print("Indexing complete!")
    else:
        print("No content extracted from documents.")


if __name__ == "__main__":
    main()
