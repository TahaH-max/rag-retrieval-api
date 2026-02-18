"""
schemas.py

This file defines the "shapes" of JSON data our API accepts and returns.

FastAPI uses Pydantic models to:
- validate incoming JSON (make sure fields exist and types are correct)
- auto-generate nice docs in /docs
"""

from pydantic import BaseModel

class QueryRequest(BaseModel):
    """
        This is the JSON body we expect for POST /query

        Example JSON:
        {
          "question": "What is photosynthesis?",
          "top_k": 5
        }
        """
    question: str
    top_k: int = 5