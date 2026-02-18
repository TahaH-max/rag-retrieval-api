#This file contains and defines the fast api web server
#it connects HTTP endpoints like /ingest and /query to the RAGCore logic in the rag core file
#gets run with uvicorn app.main:app --reload

from fastapi import FastAPI, UploadFile, File, HTTPException

from rag_core import RagCore
from schema import QueryRequest

#create fastapi application
app = FastAPI(title="Rag API (Retrival Only)", version="0.1.0")

#Rag engine for when the server starts
# Use a consistent on-disk path for Chroma data
rag = RagCore(chroma_path="chromadb", collection_name="docs")

@app.get("/health")
def health():
    #checks that server is alive
    return {"status": "ok"}

@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """
        Upload a .txt file and store it into the vector DB.

        What happens:
        - read bytes from uploaded file
        - decode into text
        - chunk + embed + store in Chroma

        Returns:
        - how many chunks got stored
        """
    # Basic validation: only allow .txt for now (simple starting point)
    filename = file.filename or "uploaded.txt"
    if not filename.lower().endswith(".txt"):
        raise HTTPException(status_code=400, detail="Only .txt files supported for now")

    # Read file contents
    raw = await file.read()

    # Convert bytes -> text
    text = raw.decode("utf-8", errors="ignore").strip()
    if not text:
        raise HTTPException(status_code=400, detail="File had no usable text")

    # Ingest into vector DB
    chunks_added = rag.ingest_text(text=text, source_name=filename)

    return {"file": filename, "chunks_added": chunks_added}

@app.post("/query")
def query(req: QueryRequest):
    """
    Ask a question and retrieve the most relevant chunks.

    IMPORTANT:
    This version DOES NOT generate a final answer yet.
    It returns the most relevant chunks (citations).
    """

    citations = rag.retrieve(question=req.question, top_k=req.top_k)

    return {
        "message": "Retrieved top matching chunks. Next step is to add answer generation (the G in RAG).",
        "question": req.question,
        "citations": citations
    }
