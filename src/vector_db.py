import faiss
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Any


class FAISSVectorStore:
    """
    FAISS-based vector database for semantic search.
    
    Why FAISS?
    - Ultra-fast similarity search on large vector collections
    - Handles 384-dimensional embeddings efficiently
    - Organizes vectors in space for sub-millisecond queries
    
    How it works:
    1. Create index: organize all vectors spatially
    2. Add vectors: index learns spatial structure
    3. Search: find top-K closest vectors in milliseconds
    
    Example:
        store = FAISSVectorStore(embedding_dim=384)
        store.add_documents(chunks, embeddings)
        results = store.search(query_embedding, k=5)
    """
    
    def __init__(self, embedding_dim: int, index_path: str = "faiss_index"):
        """
        Initialize vector store.
        
        Args:
            embedding_dim: Dimension of embeddings (384 for all-MiniLM-L6-v2)
            index_path: Path to save/load FAISS index
        """
        self.embedding_dim = embedding_dim
        self.index_path = index_path
        self.index = None
        self.metadata = []      # Track chunk metadata
        self.chunks = []        # Store actual chunk text
        self.vector_count = 0
        
        print(f"Initialized FAISSVectorStore (dim={embedding_dim})")
    
    def build_index(self, embeddings: np.ndarray):
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: numpy array of shape (n_chunks, 384)
                       Each row is one embedding
        
        Process:
        1. Create IndexFlatIP (inner product = cosine for normalized vectors)
        2. Normalize embeddings to unit vectors
        3. Add to index
        
        Why normalize?
        - dot_product(normalized_vec1, normalized_vec2) = cosine_similarity
        - Faster computation on GPUs/CPUs
        - Makes distance meaningful (between -1 and +1)
        """
        print(f"Building FAISS index from {len(embeddings)} embeddings...")
        
        # Create index
        # IndexFlatIP = exact search using inner product
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Normalize vectors to unit length
        # Essential for inner product to equal cosine similarity
        embeddings_normalized = embeddings.copy()
        faiss.normalize_L2(embeddings_normalized)
        
        # Add vectors to index
        # Index learns the spatial structure of vector space
        self.index.add(embeddings_normalized)
        self.vector_count = self.index.ntotal
        
        print(f"✓ Index built with {self.vector_count} vectors")
    
    def add_documents(
        self, 
        chunks: List[Tuple[str, dict]], 
        embeddings: np.ndarray
    ):
        """
        Add chunked documents and their embeddings to store.
        
        Args:
            chunks: List of (chunk_text, metadata) tuples
            embeddings: numpy array of shape (n_chunks, 384)
        
        Process:
        1. Extract chunk texts and metadata separately
        2. Store for later retrieval
        3. Build FAISS index on embeddings
        
        Example:
            chunks = [
                ("Machine learning is...", {"chunk_id": 0, ...}),
                ("AI is a field...", {"chunk_id": 1, ...})
            ]
            embeddings = np.array([[0.2, -0.5, ...], [0.1, 0.3, ...]])
            
            store.add_documents(chunks, embeddings)
        """
        print(f"Adding {len(chunks)} documents to store...")
        
        # Separate chunks and metadata
        for chunk_text, metadata in chunks:
            self.chunks.append(chunk_text)
            self.metadata.append(metadata)
        
        # Build index
        self.build_index(embeddings)
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5
    ) -> List[Tuple[float, int, str, dict]]:
        """
        Search for top-K similar chunks.
        
        Args:
            query_embedding: Embedding of query (shape: 384,)
            k: Number of results to return
        
        Returns:
            List of (similarity_score, chunk_index, chunk_text, metadata)
        
        Process:
        1. Reshape query to 2D (FAISS expects 2D input)
        2. Normalize query vector
        3. Search index for top-K
        4. Convert results to human-readable format
        
        Example:
            query_emb = embedder.embed_text_single("What is ML?")
            results = store.search(query_emb, k=5)
            
            for score, idx, chunk, meta in results:
                print(f"Score: {score:.3f} | Chunk: {chunk[:100]}...")
        
        Similarity scores:
            1.0  = Identical
            0.8  = Very similar
            0.5  = Moderately similar
            0.0  = Orthogonal (no similarity)
            -1.0 = Completely opposite
        """
        if self.index is None:
            raise ValueError("Index not built. Call add_documents() first.")
        
        # Reshape query: (384,) → (1, 384)
        query_reshaped = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Normalize query vector
        faiss.normalize_L2(query_reshaped)
        
        # Search: returns (distances, indices)
        # distances[0] = similarity scores for top-k
        # indices[0] = chunk indices for top-k
        distances, indices = self.index.search(query_reshaped, k)
        
        # Format results
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):  # Sanity check
                results.append((
                    float(dist),                    # Similarity score
                    idx,                            # Chunk index
                    self.chunks[idx],               # Chunk text
                    self.metadata[idx]              # Chunk metadata
                ))
        
        return results
    
    def save(self):
        """
        Save index and metadata to disk.
        
        Saves two files:
        - faiss_index: The FAISS index (vectors in spatial structure)
        - faiss_index.metadata.pkl: Chunk texts and metadata
        
        This allows reloading without re-embedding.
        """
        if self.index is None:
            raise ValueError("No index to save. Call add_documents() first.")
        
        print(f"Saving index to {self.index_path}...")
        
        # Save FAISS index
        faiss.write_index(self.index, self.index_path)
        
        # Save metadata and chunks
        metadata_path = f"{self.index_path}.metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'metadata': self.metadata
            }, f)
        
        print(f"✓ Saved index and metadata")
    
    def load(self):
        """
        Load index and metadata from disk.
        
        Allows reusing a previously built index without re-embedding.
        
        Example:
            store = FAISSVectorStore(384)
            store.load()  # Load existing index
            results = store.search(query_embedding)
        """
        print(f"Loading index from {self.index_path}...")
        
        # Load FAISS index
        self.index = faiss.read_index(self.index_path)
        self.vector_count = self.index.ntotal
        
        # Load metadata and chunks
        metadata_path = f"{self.index_path}.metadata.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.chunks = data['chunks']
            self.metadata = data['metadata']
        
        print(f"✓ Loaded index with {self.vector_count} vectors")


# Optional: Test the vector store
if __name__ == "__main__":
    print("=== Testing FAISSVectorStore ===\n")
    
    # Create dummy data
    print("--- Setup: Create dummy embeddings ---")
    embedding_dim = 384
    n_chunks = 100
    
    # Dummy chunks
    chunks = [
        (f"Chunk {i}: Machine learning is a field of AI...", 
        {"chunk_id": i, "doc_id": i % 3})
        for i in range(n_chunks)
    ]
    
    # Dummy embeddings (random, but normalized)
    embeddings = np.random.randn(n_chunks, embedding_dim).astype(np.float32)
    
    # Initialize store
    store = FAISSVectorStore(embedding_dim, index_path="results/test_index")
    
    # Test 1: Add documents
    print("\n--- Test 1: Add Documents ---")
    store.add_documents(chunks, embeddings)
    
    # Test 2: Search
    print("\n--- Test 2: Search ---")
    query_emb = np.random.randn(embedding_dim).astype(np.float32)
    results = store.search(query_emb, k=5)
    
    print(f"Found {len(results)} results:\n")
    for score, idx, chunk_text, meta in results:
        print(f"Score: {score:.3f} | Index: {idx} | Chunk: {chunk_text[:50]}...")
    
    # Test 3: Save/Load
    print("\n--- Test 3: Save and Load ---")
    store.save()
    
    store2 = FAISSVectorStore(embedding_dim, index_path="results/test_index")
    store2.load()
    
    results2 = store2.search(query_emb, k=3)
    print(f"After reload: {len(results2)} results ✓")
    
    print("\n✓ Vector store tests complete!")
