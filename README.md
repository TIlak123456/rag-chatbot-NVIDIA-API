# RAG Chatbot

A simple chatbot that answers questions from your documents using Retrieval-Augmented Generation (RAG).

## Tech Stack

- **LLM**: Anthropic Claude
- **Vector Database**: ChromaDB (local, free)
- **Embeddings**: Sentence Transformers (local, free)
- **UI**: Streamlit
- **Supported Documents**: PDF, TXT, Markdown, Web URLs

## Setup

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

```bash
cp .env.example .env
```

Edit `.env` and add your Anthropic API key:
```
ANTHROPIC_API_KEY=your_api_key_here
```

Get your API key from: https://console.anthropic.com/

### 4. Add Documents

Place your documents in the `docs/` folder, or upload them through the web interface.

### 5. Run the Chatbot

```bash
streamlit run app.py
```

The app will open at http://localhost:8501

## Usage

### Adding Documents

**Option 1: File Upload**
- Use the sidebar to upload PDF, TXT, or MD files
- Click "Index Uploaded Files" to process them

**Option 2: URL**
- Enter a URL in the sidebar
- Click "Index URL" to scrape and index the content

**Option 3: Docs Folder**
- Place files in the `docs/` folder
- Run: `python -m src.index_documents`

### Asking Questions

Type your question in the chat input and press Enter. The chatbot will:
1. Search for relevant document chunks
2. Send them to Claude with your question
3. Return an answer with source citations

## Project Structure

```
1-ChatBot/
├── app.py                 # Streamlit UI
├── src/
│   ├── document_loader.py # Load PDFs, text, markdown, URLs
│   ├── vector_store.py    # ChromaDB operations
│   ├── rag_engine.py      # RAG logic with Claude
│   └── index_documents.py # Script to index docs folder
├── docs/                  # Place your documents here
├── chroma_db/             # Vector database storage (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

## License

MIT
