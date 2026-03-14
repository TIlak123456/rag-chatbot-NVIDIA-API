---
description: How to run and develop the RAG chatbot
---

# RAG Chatbot Workflow

## Tech Stack
- **LLM**: Anthropic Claude
- **Vector DB**: ChromaDB (local, free)
- **Embeddings**: Sentence Transformers (local, free)
- **UI**: Streamlit
- **Documents**: Mixed formats (PDF, text, markdown, web URLs)

## Setup Steps

1. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

4. Add documents to the `docs/` folder (supports PDF, TXT, MD files)

5. Index your documents:
```bash
python -m src.index_documents
```

6. Run the chatbot:
```bash
streamlit run app.py
```

## Project Structure
```
1-ChatBot/
├── app.py                 # Streamlit UI
├── src/
│   ├── document_loader.py # Load PDFs, text, markdown, URLs
│   ├── vector_store.py    # ChromaDB operations
│   ├── rag_engine.py      # RAG logic with Claude
│   └── index_documents.py # Script to index docs
├── docs/                  # Place your documents here
├── chroma_db/             # Vector database storage
├── requirements.txt
├── .env.example
└── README.md
```

## Adding New Documents
1. Place files in `docs/` folder
2. Run `python -m src.index_documents`
3. Restart the Streamlit app if running
