import threading 
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field

from rag_gemini import build_chain, load_documents

load_dotenv()

DOCS_DIR = Path("docs")
ALLOWED = {".pdf", ".txt", ".md"}
MAX_BYTES = 10 * 1024 * 1024

chain = None
lock = threading.Lock()

def rebuild_index():
    global chain
    with lock:
        docs = load_documents(DOCS_DIR)
        if not any(d.page_content.strip() for d in docs):
            chain = None
        else:
            chain = build_chain(
                docs,
                GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
                ChatGoogleGenerativeAI(model="gemini-3.8-flash"),
            )    
        return len(docs)
    
@asynccontextmanager
async def lifespan(app):
    DOCS_DIR.mkdir(exist_ok=True)
    rebuild_index()
    yield
    
app =  FastAPI(title="RAG API", lifespan=lifespan)

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    
class Answer(BaseModel):
    answer: str
    
@app.get("/health")
def health():
    return {"status": "ok", "indexed": chain is not None}

@app.post("/upload")
def upload(file: UploadFile):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, "Only .pdf, .txt and .md files are allowed.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB.")
    
    path = DOCS_DIR / name
    previous = path.read_bytes() if path.exists() else None
    path.write_bytes(data)
    try:
        count = rebuild_index()
    except Exception as exc:
        if previous is None:
            path.unlink()
        else:
            path.write_bytes(previous)
        raise HTTPException(422, F"Could not index the file: {exc}")
    return {"file": name, "documents":count} 

@app.post("/ask", response_model=Answer) 
def ask(body: Question):
    if chain is None:
        raise HTTPException(409, "No documents indexed yet. Upload a file first.")
    return Answer(answer=chain.invoke(body.question))
                              