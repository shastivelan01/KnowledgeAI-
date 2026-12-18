import os
import uuid
from collections import Counter

import chromadb
from anthropic import Anthropic
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE, OVERLAP, TOP_K = 800, 150, 5
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you used like [1] or [2][3] right after the sentence they support. "
    "If the answer is not in the context, say you could not find it in the documents. "
    "Keep answers short and in plain language."
)

app = FastAPI(title="KnowledgeHub AI")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # step 4: text -> embedding
db = chromadb.PersistentClient(path="data/chroma")  # step 5: vector database
col = db.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
_llm = None


def llm():
    global _llm
    if _llm is None:
        _llm = Anthropic()  # reads ANTHROPIC_API_KEY
    return _llm


def split(text: str):
    """Step 3: cut text into overlapping chunks."""
    text = " ".join(text.split())
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i : i + CHUNK_SIZE])
        i += CHUNK_SIZE - OVERLAP
    return chunks


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            results.append({"name": f.filename, "error": "Only PDF files are supported"})
            continue
        reader = PdfReader(f.file)  # step 2: extract text
        col.delete(where={"source": f.filename})  # re-upload replaces the old copy
        ids, docs, metas = [], [], []
        for page_no, page in enumerate(reader.pages, 1):
            for chunk in split(page.extract_text() or ""):
                ids.append(str(uuid.uuid4()))
                docs.append(chunk)
                metas.append({"source": f.filename, "page": page_no})
        if docs:
            col.add(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=embedder.encode(docs).tolist(),
            )
        results.append({"name": f.filename, "chunks": len(docs)})
    return results


@app.get("/api/documents")
def documents():
    metas = col.get(include=["metadatas"])["metadatas"]
    counts = Counter(m["source"] for m in metas)
    return [{"name": n, "chunks": c} for n, c in sorted(counts.items())]


@app.delete("/api/documents/{name}")
def delete_document(name: str):
    col.delete(where={"source": name})
    return {"deleted": name}


class Question(BaseModel):
    question: str


@app.post("/api/ask")
def ask(q: Question):
    if col.count() == 0:
        raise HTTPException(400, "Upload some documents first.")
    emb = embedder.encode([q.question]).tolist()  # step 7
    hits = col.query(query_embeddings=emb, n_results=TOP_K)  # step 8
    found = list(zip(hits["documents"][0], hits["metadatas"][0]))
    context = "\n\n".join(
        f"[{i}] ({m['source']}, page {m['page']})\n{d}" for i, (d, m) in enumerate(found, 1)
    )
    try:
        reply = llm().messages.create(  # step 9
            model=MODEL,
            max_tokens=1000,
            system=SYSTEM,
            messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q.question}"}],
        )
    except Exception as e:
        raise HTTPException(500, f"LLM error: {e}")
    return {
        "answer": reply.content[0].text,
        "sources": [  # step 10
            {"n": i, "source": m["source"], "page": m["page"], "snippet": d[:300]}
            for i, (d, m) in enumerate(found, 1)
        ],
    }


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")
