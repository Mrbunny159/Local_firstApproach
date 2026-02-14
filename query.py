import chromadb
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
DB_PATH = "database"
MODEL_NAME = "all-MiniLM-L6-v2"

def search_documents(query_text):
    # 1. Load the AI Brain (Embeddings)
    # Note: We load the same model we used for ingestion.
    print("--> Loading AI Model...")
    model = SentenceTransformer(MODEL_NAME)

    # 2. Connect to the Existing Database
    print(f"--> Connecting to database at '{DB_PATH}'...")
    client = chromadb.PersistentClient(path=DB_PATH)
    
    # Get the collection we created earlier
    try:
        collection = client.get_collection(name="docs_collection")
    except ValueError:
        print("ERROR: Collection not found! Did you run ingest.py?")
        return

    # 3. Convert Question to Vector
    print(f"--> Analyzing Question: '{query_text}'")
    query_vector = model.encode([query_text]).tolist()

    # 4. Search for the Closest Match (The "Nearest Neighbor")
    results = collection.query(
        query_embeddings=query_vector,
        n_results=3  # Bring back the top 3 best chunks
    )

    # 5. Display Results
    print("\n=== TOP RESULTS ===")
    
    # The results object is a bit messy, so we loop through it cleanly
    # results['documents'][0] is the list of documents for the first query
    for i, doc in enumerate(results['documents'][0]):
        source = results['metadatas'][0][i]['source']
        page = results['metadatas'][0][i]['page']
        score = results['distances'][0][i]  # Lower score = Better match
        
        print(f"\n[Result {i+1}] (Score: {score:.4f})")
        print(f"Source: {source} (Page {page})")
        print(f"Content: {doc}...") 
        print("-" * 40)

if __name__ == "__main__":
    # You can change this question to anything inside your PDF!
    my_question = input("\nType your question here: ")
    search_documents(my_question)