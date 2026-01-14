import time
import numpy as np
import hdbscan
from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.preprocessing import MinMaxScaler
from pymongo import MongoClient

# --- CONFIGURATION ---
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "aura_brain"
COLLECTION_NAME = "long_term_memory"

# THE BRAIN LIMIT
TOTAL_MEMORY_LIMIT = 100  # Max number of memories allowed in the whole system

# Setup Embedder & Database
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
client = MongoClient(MONGO_URI)
db = client[DB_NAME]
collection = db[COLLECTION_NAME]

def get_active_memories():
    """Fetches all non-archived memories."""
    return list(collection.find({"archived": False}))

def calculate_utility_scores(memories):
    """
    Calculates a 'Utility Score' (0.0 to 1.0) for every memory.
    Formula: 40% Frequency + 30% Recency + 30% Explicit Importance
    """
    if not memories: return []

    # Extract features
    freqs = np.array([m.get("access_count", 1) for m in memories]).reshape(-1, 1)
    timestamps = np.array([m.get("timestamp", 0) for m in memories]).reshape(-1, 1)
    imps = np.array([m.get("importance", 0.5) for m in memories]).reshape(-1, 1)

    # Normalize them to 0-1 range
    scaler = MinMaxScaler()
    try:
        norm_freq = scaler.fit_transform(freqs) if np.std(freqs) > 0 else np.zeros_like(freqs)
        norm_recency = scaler.fit_transform(timestamps) if np.std(timestamps) > 0 else np.zeros_like(timestamps)
        norm_imp = scaler.fit_transform(imps) if np.std(imps) > 0 else np.zeros_like(imps)
    except:
        norm_freq, norm_recency, norm_imp = freqs, timestamps, imps

    # Calculate Score
    scores = (0.4 * norm_freq) + (0.3 * norm_recency) + (0.3 * norm_imp)
    
    for i, m in enumerate(memories):
        m["utility_score"] = float(scores[i])
        
    return memories

def run_self_balancing_cycle():
    print("\n🧠 STARTING CORTEX OPTIMIZATION...")

    # 1. LOAD DATA
    memories = get_active_memories()
    if len(memories) < 5:
        print("⏳ Brain too empty to cluster. Waiting for more data.")
        return

    # 2. AUTO-CLUSTERING (HDBSCAN)
    # HDBSCAN finds clusters automatically without being told 'k'
    print("🧩 Clustering memories...")
    texts = [m["text"] for m in memories]
    vectors = embeddings.embed_documents(texts)
    
    # min_cluster_size=2 means even small detailed groups are kept
    clusterer = hdbscan.HDBSCAN(min_cluster_size=2, metric='euclidean')
    labels = clusterer.fit_predict(vectors)

    # Group memories by Cluster ID
    clusters = {}
    for i, m in enumerate(memories):
        cid = int(labels[i])
        if cid not in clusters: clusters[cid] = []
        clusters[cid].append(m)

    # 3. CALCULATE "CLUSTER GRAVITY" (Importance)
    # We decide how much space each cluster deserves based on the avg score of its items
    cluster_gravity = {}
    total_system_gravity = 0
    
    for cid, items in clusters.items():
        # Score items inside first
        items = calculate_utility_scores(items)
        
        if cid == -1:
            # Noise cluster (random facts) gets low priority
            avg_score = 0.1 
        else:
            # Calculate average utility of the cluster
            avg_score = np.mean([m["utility_score"] for m in items])
        
        cluster_gravity[cid] = avg_score
        total_system_gravity += avg_score

    print(f"📊 Cluster Gravity Analysis: {cluster_gravity}")

    # 4. ALLOCATE STORAGE QUOTAS
    # Distribute the TOTAL_MEMORY_LIMIT based on gravity
    cluster_quotas = {}
    for cid, gravity in cluster_gravity.items():
        # Formula: (Cluster Gravity / Total Gravity) * Limit
        share = gravity / total_system_gravity
        quota = int(share * TOTAL_MEMORY_LIMIT)
        cluster_quotas[cid] = max(quota, 1) # Ensure at least 1 slot

    # 5. EXECUTE PRUNING (The "Reaper")
    # Go through each cluster and kill items if they exceed their quota
    
    global_victims = []

    for cid, items in clusters.items():
        quota = cluster_quotas[cid]
        current_size = len(items)
        
        # Sort by Utility (Lowest First)
        items.sort(key=lambda x: x["utility_score"])
        
        if current_size > quota:
            # Cluster is too fat -> Prune lowest value items
            excess = current_size - quota
            victims = items[:excess]
            
            print(f"✂️ Cluster {cid} is over quota ({current_size}/{quota}). Removing {excess} items.")
            
            for v in victims:
                # Mark as archived in MongoDB
                collection.update_one({"_id": v["_id"]}, {"$set": {"archived": True}})
                print(f"   ❌ FORGETTING: {v['text']}")
        
        else:
            # Cluster is important -> It gets to keep its space (and maybe grow later)
            print(f"✅ Cluster {cid} is healthy ({current_size}/{quota}).")

    # 6. EMERGENCY GLOBAL PRUNE
    # If a NEW topic arrives and forces the Total Count > Limit, we must kill the weakest links globally
    
    # Re-check total count after cluster pruning
    remaining_memories = get_active_memories()
    if len(remaining_memories) > TOTAL_MEMORY_LIMIT:
        print("⚠️ SYSTEM OVERLOAD. Performing Emergency Global Pruning...")
        
        remaining_memories = calculate_utility_scores(remaining_memories)
        remaining_memories.sort(key=lambda x: x["utility_score"])
        
        excess = len(remaining_memories) - TOTAL_MEMORY_LIMIT
        global_victims = remaining_memories[:excess]
        
        for v in global_victims:
            collection.update_one({"_id": v["_id"]}, {"$set": {"archived": True}})
            print(f"   ☠️ GLOBAL FORGET: {v['text']}")

    print("🏁 Optimization Cycle Complete.\n")

if __name__ == "__main__":
    while True:
        run_self_balancing_cycle()
        # Run this optimization every 1 hour (or whenever you want)
        print("sleeping for 1 hour...")
        time.sleep(3600)