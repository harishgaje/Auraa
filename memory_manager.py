import os
import time
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from pymongo import MongoClient

# --- CONFIGURATION ---
FAISS_PATH = "jarvis_faiss_index"
MONGO_URI = "mongodb://localhost:27017/" # Default local MongoDB port
DB_NAME = "aura_brain"
COLLECTION_NAME = "long_term_memory"

# Setup Embedder
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Setup MongoDB Connection (Replaces JSON File)
try:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    collection = db[COLLECTION_NAME]
    print("✅ Connected to MongoDB")
except Exception as e:
    print(f"❌ MongoDB Connection Error: {e}")

# In-Memory Short Term Storage (RAM)
short_term_history = [] 

# --- 1. SHORT TERM MEMORY (RAM) ---
def update_short_term_memory(user_input, ai_reply):
    """Saves the last 10 turns as proper chat messages."""
    global short_term_history
    
    # 1. Append User Message
    short_term_history.append({"role": "user", "content": user_input})
    
    # 2. Append AI Reply
    short_term_history.append({"role": "assistant", "content": ai_reply})
    
    # Keep only last 10 messages (5 turns)
    if len(short_term_history) > 10:
        short_term_history = short_term_history[-10:]

def get_recent_chat_history():
    """Returns the list of message objects for the AI."""
    return short_term_history

# --- 2. LONG TERM MEMORY (MONGODB + FAISS) ---
def save_long_term_memory(text):
    """Saves a permanent fact to MongoDB (Storage) and FAISS (Search)."""
    
    # A. Save Raw Log to MongoDB
    new_entry = {
        "text": text, 
        "timestamp": time.time(), 
        "type": "memory",
        "access_count": 1,
        "importance": 0.5,
        "archived": False
    }
    
    try:
        # Insert into MongoDB
        inserted_id = collection.insert_one(new_entry).inserted_id
        print(f"✅ Saved to MongoDB ID: {inserted_id}")

        # B. Save Vector to FAISS (The Optimizer)
        # We save the text into FAISS so we can search it fast.
        if os.path.exists(FAISS_PATH):
            db_index = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
            db_index.add_texts([text])
        else:
            db_index = FAISS.from_texts([text], embeddings)
            
        db_index.save_local(FAISS_PATH)
        print(f"✅ Memory Optimized (FAISS): {text}")
        return True

    except Exception as e:
        print(f"❌ Save Error: {e}")
        return False

def search_long_term_memory(query):
    """Retrieves similar facts using FAISS (The fast index)."""
    if not os.path.exists(FAISS_PATH): return ""
    
    try:
        # Load the Optimizer
        db_index = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        
        # Search for similar vectors
        results = db_index.similarity_search(query, k=2)
        
        if not results:
            return ""

        # Optional: In a pro system, you would take the result, get its ID,
        # and then update the 'access_count' in MongoDB here.
        
        return "\n".join([r.page_content for r in results])
    except Exception as e:
        print(f"❌ Search Error: {e}")
        return ""