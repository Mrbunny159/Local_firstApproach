from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
import os

from fastapi.middleware.cors import CORSMiddleware

# ... (Previous code: app = FastAPI(...)) ...

# ADD THIS BLOCK:
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)
# --- SETUP ---
app = FastAPI(title="Local RAG System", version="1.0")

# Paths (Assuming we run this from the main project folder)
DB_PATH = "database"
MODEL_NAME = "all-MiniLM-L6-v2"

# Global variables to hold the AI in memory
model = None
collection = None

# --- DATA MODELS (For Input/Output) ---
class QueryRequest(BaseModel):
    question: str
    num_results: int = 3

# --- STARTUP EVENT ---
# This runs once when the server starts
@app.on_event("startup")
def load_resources():
    global model, collection
    print("--> SERVER STARTUP: Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME)
    
    print("--> SERVER STARTUP: Connecting to Database...")
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_collection(name="docs_collection")
    print("--> READY! System is online.")

# --- ENDPOINTS ---

@app.get("/")
def home():
    return {"message": "System is Online. Go to /docs to test the AI."}

@app.post("/search")
def search_documents(request: QueryRequest):
    if not model or not collection:
        raise HTTPException(status_code=500, detail="System not initialized")

    # 1. Convert Question to Vector
    print(f"Received query: {request.question}")
    query_vector = model.encode([request.question]).tolist()

    # 2. Search Database
    results = collection.query(
        query_embeddings=query_vector,
        n_results=request.num_results
    )

    # 3. Format Response
    clean_results = []
    # Loop through the first list of results
    if results['documents']:
        for i in range(len(results['documents'][0])):
            clean_results.append({
                "content": results['documents'][0][i],
                "source": results['metadatas'][0][i]['source'],
                "page": results['metadatas'][0][i]['page'],
                "score": results['distances'][0][i]
            })

    return {"results": clean_results}   