# KnowledgeHub AI


I build this software for analyze and summerize  pdf , doc , csv ect ofc with the help of AI you can replace with ur free local ollama models 

Upload PDFs, ask questions, get answers with page references (RAG).

## Run

1. Install Python 3.10+.
2. In this folder:
       pip install -r requirements.txt
3. Set your key (get one at console.anthropic.com):
   - Windows PowerShell: `$env:ANTHROPIC_API_KEY="your-key"`
   - Windows CMD:        `set ANTHROPIC_API_KEY=your-key`
   - Mac/Linux:          `export ANTHROPIC_API_KEY=your-key`
4. Start:
       uvicorn app:app --reload
5. Open http://127.0.0.1:8000

First start downloads a small embedding model (~90 MB). Needs internet once.

## How it maps to the 10 steps

| Step | Where |
|---|---|
| 1 Upload | `/api/upload`, static/index.html |
| 2 Extract text | `PdfReader` in app.py |
| 3 Chunk | `split()` (800 chars, 150 overlap) |
| 4 Embed | `SentenceTransformer` (local, free) |
| 5 Vector DB | ChromaDB, saved in `data/chroma` |
| 6-8 Question, embed, find top 5 chunks | `/api/ask` |
| 9 LLM answer | Claude, told to use only the chunks |
| 10 References | Sources list: file name + page number |

## Limits
- PDFs with scanned images (no real text) will not work. They need OCR.
- Change `CHUNK_SIZE`, `TOP_K`, or `ANTHROPIC_MODEL` at the top of app.py.
