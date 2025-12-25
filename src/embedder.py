from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
import time

class Embedder: 
  """
    Converts text chunks into semantic vectors (embedding).

    Why we need this:
    - RAG vector search needs numerical vectors, not raw text
    - Embeddings capture semantic meanings of text
    - Similar concepts -> similar vectors -> better search

    Model: all-MiniLM-L6-v2
    - Pre-trained on millions of sentence pairs
    - 384-dimensional outputs
    - ~30MB, runs of CPU
    - Standard for production RAG systems

    Example:
      embedder = Embedder()
      texts = "Machine learning is AI", "Dogs are animals"]
      embeddings = embedder.embed_texts(texts)
      print(embeddings.shape)  # (2, 384)
  """

  def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
    """
    Initialize embedder with pre-trained model.

    Args:
      model_name: Hugging Face model identifier
                  all-MiniLM-L6-v2 = lightweight, fast, production-ready
    """
    print(f"Loading embedding model: {model_name}")
    self.model = SentenceTransformer(model_name)
    self.embedding_dim = self.model.get_sentence_embedding_dimension()
    print(f"✓ Model loaded. Embedding dimension: {self.embedding_dim}")

  
  def embed_texts(
      self,
      texts: Union[str, List[str]],
      batch_size: int = 32,
      show_progress: bool = True
  ) -> np.ndarray:
    """
    Convert text to embeddings (vectors).

    Args:
      texts: Single string or list of strings
      batch_size: How many texts to process at once (default 32)
      show_progress: Show progress bar

    Returns:
      numpy array of shape (n_texts, 384)
      - Each row is one embedding
      - 384 numbers representing semantic meaning
        
    Why batch_size=32?
      - Balance between speed (batching) and memory (not too large)
      - Typical sweet spot for CPU/GPU
        
    Example:
      embedding = embedder.embed_texts("Hello world")
      embeddings = embedder.embed_texts(["Hello", "World"])
      print(embedding.shape)   # (384,)
      print(embeddings.shape)  # (2, 384)
    """
    # Handle single string
    if isinstance(texts, str):
      texts = [texts]

    print(f"Encoding {len(texts)} texts (batch_size={batch_size})...")
    start_time = time.time()

    # Encode texts
    embeddings = self.model.encode(
      texts,
      batch_size=batch_size,
      show_progress_bar=show_progress,
      convert_to_numpy=True
    )

    elapsed = time.time() - start_time
    rate = len(texts) / elapsed

    print(f"✓ Encoded {len(texts)} texts in {elapsed:.2f}s ({rate:.0f} texts/sec)")

    # Ensure float32 for FAISS compatibility
    return embeddings.astype(np.float32)
  

  def embed_text_single(self, text: str) -> np.ndarray:
    """
    Embed a single text (convenience method).

    Args:
      text: Single string

    Returns:
      1D array of shape (384, )

    Example:
      embedding = embedder.embed_text_single("Hello World")
      print(embedding.shape) #(384, )
    """

    embedding = self.embed_texts(text, show_progress=False)
    return embedding[0]

  def get_embedding_dim(self) -> int:
    """Get embedding dimension (always 384 for all-MiniLM-L6-v2)"""
    return self.embedding_dim
  

# Optional: Test the embedder (for learning)
if __name__ == "__main__":
  print("=== Testing Embedder ===\n")
    
    # Initialize
  embedder = Embedder()
    
  # Test 1: Single text
  print("\n--- Test 1: Single Text ---")
  text1 = "Machine learning is a subset of artificial intelligence"
  embedding1 = embedder.embed_text_single(text1)
  print(f"Text: '{text1}'")
  print(f"Embedding shape: {embedding1.shape}")
  print(f"First 10 values: {embedding1[:10]}")
    
  # Test 2: Multiple texts (batch)
  print("\n--- Test 2: Batch Encoding ---")
  texts = [
    "Machine learning is artificial intelligence",
    "Dogs are animals",
    "Python is a programming language",
    "AI and machine learning are related fields"
  ]
  embeddings = embedder.embed_texts(texts)
  print(f"Embeddings shape: {embeddings.shape}")
    
  # Test 3: Similarity check (preview of Step 3)
  print("\n--- Test 3: Semantic Similarity (Preview) ---")
  from scipy.spatial.distance import cosine
    
  # These two texts are semantically similar
  sim_score_1_4 = 1 - cosine(embeddings[0], embeddings[3])
  print(f"Similarity (text 1 & 4): {sim_score_1_4:.3f}")
    
  # These two texts are semantically different
  sim_score_1_2 = 1 - cosine(embeddings[0], embeddings[1])
  print(f"Similarity (text 1 & 2): {sim_score_1_2:.3f}")
    
  print("\n✓ Embedder tests complete!")