"""
rag_core.py

This file contains the "core RAG logic" (without the web API stuff).

What we do here:
1) Chunk documents into smaller pieces
2) Convert each chunk to an embedding vector
3) Store embeddings + chunk text in a vector database (Chroma)
4) For a user question, embed the question and retrieve the most similar chunks

NOTE:
- This version does RETRIEVAL only (the R in RAG).
- It does NOT generate a final natural-language answer yet.
  (We will add the "G" later with an LLM.)
"""

import uuid
from typing import List, Dict, Any

import chromadb
from sentence_transformers import SentenceTransformer

class RagCore:
    def __init__(self, chroma_path: str = "chromadb", collection_name: str = "docs"):
        """
                This runs once when the server starts.

                chroma_path:
                    Folder where Chroma stores data on disk.
                collection_name:
                    Like a "table name" where chunks are stored.
                """
        #Loads up embedding model for turning text into vectors
        #all-Mini... is a small model that runs locally
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        #Creates and opens a persistent Chroma database stored on disk
        self.client = chromadb.PersistentClient(path=chroma_path)

        #gets or creates the docs collection which is a table like storage
        self.collection = self.client.get_or_create_collection(collection_name)

    def chunk_text(self, text: str, size: int = 800, overlap: int = 150) -> List[str]:
        """
                Splits a large text string into smaller overlapping chunks.

                Why chunking?
                - Vector DB retrieval works better when documents are broken into pieces.
                - If you embed a huge document, it loses detail.

                size:
                    Approx number of characters per chunk.
                overlap:
                    How many characters overlap between chunks.
                    This helps avoid losing context at chunk boundaries.
                """
        chunks = []
        start = 0

        #building chunks of text until string is finished
        while start < len(text):
            end = min(len(text), start + size)
            chunk = text[start:end].strip()
            #only adding real non-empty chunks to list
            if chunk:
                chunks.append(chunk)
            #move the start forward, but keep the overlap
            start+=max(1, size - overlap)
        return chunks

    def ingest_text(self, text: str, source_name: str) -> int:
        """
                Ingests (stores) a document into the vector DB.

                Steps:
                1) Chunk the text
                2) Embed each chunk into a vector
                3) Store {id, chunk text, embedding vector, metadata} in Chroma

                Returns:
                    number of chunks stored
                """
        chunks = self.chunk_text(text)
        if not chunks:
            return 0

        #create embeddings for chunks
        #normalize_embeddings lets the similarity searching behave well
        embeddings = self.embedder.encode(chunks, normalize_embeddings=True).tolist()

        #Unique id's for each chunk
        ids = [str(uuid.uuid4()) for _ in chunks]

        #store metadata for citations (so we can show file name + chunk #)
        metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

        #store into Chroma DB
        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
        return len(chunks)

    def retrieve(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
                Retrieves the most relevant stored chunks for a given question.

                Steps:
                1) Embed the question into a vector
                2) Ask Chroma for the nearest chunks (most similar embeddings)

                Returns:
                    A list of citation objects like:
                    {
                      "source": "...",
                      "chunk_index": 2,
                      "text_preview": "...",
                      "full_text": "..."
                    }
                """
        #embed question
        q_emb = self.embedder.encode([question], normalize_embeddings=True).tolist()[0]

        #query Chroma DB to find matching chunks
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            include=["documents", "metadatas"]
        )

        docs = res["documents"][0]
        metas = res["metadatas"][0]

        citations = []
        for doc, meta in zip(docs, metas):
            citations.append({
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", -1),
                "text_preview": doc[:300],
                "full_text": doc
            })
        return citations




