# config.py
import os

CONFIG = {
    # Chunking
    "CHUNK_SIZE": 512,
    "CHUNK_OVERLAP": 100,
    
    # Embeddings
    "EMBEDDING_MODEL": "all-MiniLM-L6-v2",
    "EMBEDDING_DIM": 384,
    
    # Retrieval
    "TOP_K": 5,  # Return top 5 chunks per query
    "SIMILARITY_THRESHOLD": 0.5,
    
    # Paths
    "DATA_DIR": "./data",
    "RESULTS_DIR": "./results",
    "QUERIES_FILE": "./test_queries.json"
}

# Auto-create directories
os.makedirs(CONFIG['DATA_DIR'], exist_ok=True)
os.makedirs(CONFIG['RESULTS_DIR'], exist_ok=True)
