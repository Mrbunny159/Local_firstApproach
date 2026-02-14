import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# --- CONFIGURATION ---
DATA_PATH = "documents"
DB_PATH = "database"
MODEL_NAME = "all-MiniLM-L6-v2"

def ingest_documents():
    # 1. Check if documents exist
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Folder '{DATA_PATH}' not found.")
        return
    
    files = [f for f in os.listdir(DATA_PATH) if f.endswith(".pdf")]
    if not files:
        print(f"ERROR: No PDF files found in '{DATA_PATH}'. Please add one!")
        return

    print(f"--> Found {len(files)} PDF(s). Processing...")

    # 2. Load and Chunk PDFs
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # Characters per chunk
        chunk_overlap=50      # Overlap to keep context
    )

    for file in files:
        file_path = os.path.join(DATA_PATH, file)
        print(f"   Reading: {file}...")
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        chunks = text_splitter.split_documents(docs)
        all_chunks.extend(chunks)
        print(f"   Split into {len(chunks)} chunks.")

    # 3. Initialize AI Model & Database
    print("--> Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME)
    
    print("--> Connecting to Vector Database...")
    client = chromadb.PersistentClient(path=DB_PATH) # Save to disk!
    
    # Delete old collection if it exists (for fresh start)
    try:
        client.delete_collection(name="docs_collection")
    except:
        pass
        
    collection = client.create_collection(name="docs_collection")

    # 4. Embed and Store
    print("--> Embedding and Storing data (This may take a moment)...")
    
    # Prepare data for ChromaDB
    documents_text = [chunk.page_content for chunk in all_chunks]
    ids = [f"id_{i}" for i in range(len(all_chunks))]
    metadatas = [{"source": chunk.metadata['source'], "page": chunk.metadata['page']} for chunk in all_chunks]
    
    # Generate Embeddings
    embeddings = model.encode(documents_text).tolist()

    # Add to DB
    collection.add(
        documents=documents_text,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print("------------------------------------------------")
    print(f"SUCCESS: {len(all_chunks)} chunks stored in the database!")
    print("------------------------------------------------")

if __name__ == "__main__":
    ingest_documents()