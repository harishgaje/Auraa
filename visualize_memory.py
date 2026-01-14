import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from langchain_huggingface import HuggingFaceEmbeddings
from pymongo import MongoClient

# --- CONFIGURATION ---
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "aura_brain"
COLLECTION_NAME = "long_term_memory"

def visualize_brain():
    # 1. CONNECT TO MONGODB
    try:
        client = MongoClient(MONGO_URI)
        db = client[DB_NAME]
        collection = db[COLLECTION_NAME]
        
        # Fetch only active memories (ignore archived ones)
        cursor = collection.find({"archived": False})
        data = list(cursor)
        
    except Exception as e:
        print(f"❌ Connection Error: {e}")
        return

    if len(data) < 3:
        print(f"⚠️ Not enough memories to visualize yet. Found: {len(data)}")
        print("   (Talk to Aura more to build up clusters!)")
        return

    # Extract text from MongoDB objects
    texts = [entry["text"] for entry in data]
    print(f"🧠 Analyzing {len(texts)} memories from MongoDB...")

    # 2. GENERATE VECTORS
    # We use the same model as the rest of your system
    print("⏳ Calculating math vectors... (This uses CPU)")
    embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectors = embeddings_model.embed_documents(texts)

    # 3. REDUCE DIMENSIONS (384 -> 2)
    # This squashes the complex AI math onto a flat 2D graph
    pca = PCA(n_components=2)
    reduced_vectors = pca.fit_transform(vectors)

    # 4. PLOT THE CLUSTERS
    plt.figure(figsize=(14, 10))
    
    # Extract X and Y coordinates
    x_coords = reduced_vectors[:, 0]
    y_coords = reduced_vectors[:, 1]

    # Draw the dots
    # We use 'c' (color) based on the order to show time progression roughly
    colors = np.linspace(0, 1, len(texts)) 
    plt.scatter(x_coords, y_coords, c=colors, cmap='viridis', alpha=0.7, edgecolors='black', s=150)

    # Add labels (The text of the memory)
    for i, text in enumerate(texts):
        # Shorten text to keep graph clean
        label = text[:25] + "..." if len(text) > 25 else text
        
        plt.annotate(
            label, 
            (x_coords[i], y_coords[i]), 
            fontsize=10, 
            xytext=(8, 8), 
            textcoords='offset points',
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8)
        )

    plt.title(f"Aura's Mind Map ({len(texts)} Memories)", fontsize=16, fontweight='bold')
    plt.xlabel("Concept Axis X (Similar topics group together)", fontsize=12)
    plt.ylabel("Concept Axis Y", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Remove borders for a cleaner look
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    # Show the plot
    print("✅ Opening Visualization Window...")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    visualize_brain()