import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load the AI Model (The "Brain")
print("--> Loading AI Model (this will download ~90MB first time)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Setup the Vector Database (The "Memory")
print("--> Creating temporary Vector Database...")
# We use a temporary client for this test
client = chromadb.Client() 
collection = client.create_collection("test_collection")

# 3. Add some dummy knowledge
print("--> Teaching the AI two facts...")
docs = [
    "Python is a high-level programming language known for its simplicity.",
    "The mitochondria is the powerhouse of the cell."
]
# Convert text to numbers (Vectors)
embeddings = model.encode(docs).tolist()

# Store in database
collection.add(
    documents=docs,
    embeddings=embeddings,
    ids=["id1", "id2"]
)

# 4. Ask a question
question = "What is known for being simple code?"
print(f"--> Asking: '{question}'")

# Convert question to vector and search
query_vec = model.encode([question]).tolist()
results = collection.query(query_embeddings=query_vec, n_results=1)

print("------------------------------------------------")
print(f"Found Answer: {results['documents'][0][0]}")
print("------------------------------------------------")
print("SUCCESS: The system is working!")