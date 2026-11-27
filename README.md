# Smart Campus & Academic Research Assistant

A Flask web app combining sample campus FAQs with a PDF-based RAG study assistant. PDF text is chunked and retrieved using TF-IDF similarity; Ollama generates answers from retrieved excerpts and includes source references.

## Setup
1. Install Python 3.10+ and Ollama.
2. In terminal, from this folder: `pip install -r requirements.txt`
3. Install/download the model: `ollama pull llama3.2`
4. Ensure Ollama is running.
5. Start Flask: `python app.py`
6. Open http://127.0.0.1:5000

Upload text-based PDF notes in Academic Study mode. Campus FAQ mode uses a sample FAQ dataset in `app.py`. Replace those answers with verified university information.

**Note:** Scanned PDFs without selectable text are not supported in this starter version. Academic answer generation uses a local Ollama model.
