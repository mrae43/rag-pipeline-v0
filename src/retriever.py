import numpy as np
from typing import List, Tuple, Dict, Any
import time

from embedder import Embedder
from vector_db import FAISSVectorStore

class Retriever:
  """
  Handles all retrieval & search logic for RAG pipeline.

  Responsibilities:
  - Embed user queries
  - Search vector store
  - Format Search result
  - Provide ranking/filtering utilities

  Decoupled from document management (loading, chunking, indexing).
  This separations makes retrieval logic testable & reusable.

  Example:
      retriever = Retriever(embedder, vector_store)
      results = retriever.retrieve("What is ML?", top_k=5)

      for score, chunk, metadata in results:
          print(f"[{score:.2f}] {chunk}")
  """

  def __init__(self, embedder:Embedder, vector_store:FAISSVectorStore):
    """
    Initialize retriever with dependencies.

    Args:
        embedder: Embedder instance of converting queries to vectors
        vector_store: FAISSVectorStore instance of similarity search

    Why dependency injection?
    - Decouples retriever from implementation details
    - Easy to test (pass mock embedder/vector_store)
    - Easy to swap components (different embedders, different stores)

    Example:
        embedder = Embedder("all-MiniLM-L6-v2")
        vector_store = FAISSVectorStore(384)
        retriever = Retriever(embedder, vector_store)
    """
    self.embedder = embedder
    self.vector_store = vector_store
  
  def is_index_loaded(self) -> bool:
    """
    Check if vector store is ready for search

    Returns:
        True if index exists & is ready
    
    Example:
        if retriever.is_index_loaded():
            results = retriever.retrieve(query)
        else:
            print("Index not loaded. Load it first.")
    """

    return self.vector_store is not None
  
  def retrieve(
      self,
      query: str,
      top_k: int = 5,
      score_threshold: float = 0.0
  ) -> List[Tuple[float, str, Dict]]:
    """
    Retrieve top-K most relevant chunks for a query

    Args:
        query: User question or search text
        top_k: Maximum number of results to return
        score_treshold: Only return results with similarity >= threshold
                        Range: 0.0 (all results) to 1.0 (only perfect matches)
    Returns:
        List of (similarity_score, chunk_text, metadata) tuples
        Sorted by relevance (highest score first)

    Process:
    1. Embed query to 384-dimensional vector
    2. Search vector store for top-K similar chunks
    3. Filter results by similarity threshold
    4. Format & return results

    Similarity Score Interpretation:
        0.9+ = Excellent match (definitely relevant)
        0.7-0.9 = Good match (probably relevant)
        0.5-0.7 = Moderate match (might be relevant)
        <0.5 = Weak match (probably not relevant)

    Example:
        # Get top 5 results, all with similarity > 0.5
        results = retriever.retrieve(
            "What is machine learning?",
            top_k=5,
            score_threshold=0.5
        )
            
        for score, chunk, meta in results:
            print(f"Score: {score:.2f}")
            print(f"Chunk: {chunk[:100]}...")
            print(f"From: {meta['filename']}")
        
    Raises:
        ValueError: If index is not loaded
        
    Performance:
        Embedding query: ~10ms
        Searching index: ~1-2ms
        Total per query: ~15-20ms
    """

    if not self.is_index_loaded():
        raise ValueError(
          "Vector store not initialized. "
          "Load or build index first"
        )
    
    # Step 1: Embed query
    # Convert user query string to 384-dim semantic vector
    query_embedding = self.embedder.embed_text_single(query)

    # Step 2: Search vector store
    # FAISS finds top-K closest vectors hierarchically (1-2ms)
    search_results = self.vector_store.search(query_embedding, k=top_k)

    # Step 3: Format results & apply threshold
    results = []
    for score, idx, chunk_text, metadata in search_results:
      if score >= score_threshold:
        results.append((score, chunk_text, metadata))
    
    return results
  
  def retrieve_batch(
      self,
      queries: List[str],
      top_k: int = 5,
      score_threshold: float = 0.0
  ) -> List[Tuple[float, str, Dict]]:
    """
    Retrieve results for multiple query

    Args:
        queries: List of query strings
        top_k: Results per query
        score_threshold: Similarity threshold per query
    
    Returns:
        List of result lists (one per query)
        results[i] = list of results for queries[i]
    
    Process:
    1. For each query, call retrieve()
    2. Collect all results
    3. Return as list of lists
    
    Use-case:
    - Batch evaluation (test 50-100 queries)
    - Processing multiple user requests
    - Benchmarking retrieval performance

    Example:
        queries = [
            "What is machine learning?",
            "Explain deep learning",
            "How does backpropagation work?"
        ]
            
        all_results = retriever.retrieve_batch(queries, top_k=3)
            
        for query, results in zip(queries, all_results):
            print(f"Query: {query}")
            print(f"Results: {len(results)}")
            for score, chunk, meta in results:
                print(f"  [{score:.2f}] {chunk[:50]}...")
        
    Performance:
        3 queries: ~50ms
        100 queries: ~1.5-2 seconds
        Linear time complexity: O(n_queries) 
    """

    all_results = []

    for query in queries:
      results = self.retrieve(query, top_k, score_threshold)
      all_results.append(results)
    
    return all_results
  
  def retrieve_with_context(
      self,
      query: str,
      top_k: int = 5,
      context_size: int = 1
  ) -> List[Tuple[float, str, str, Dict]]:
    """
    Retrieve results with additional context chunks

    Args:
        query: user question
        top_k: Number of main results
        context_size: How many chunks before/after to include
    
    Returns:
        List of (score, main_chunk, context_chunk, metadata)

    Why context?
    - Relevant chunks often appear together
    - Context chunks provide additional information
    - Improves downstream generation quality

    Example:
        results = retriever.retrieve_with_context(
            "What is ML?",
            top_k=3,
            context_size=1  # Include chunk before + after
        )
        
    Note:
    - Implementation would need to track chunk ordering
    - More complex, deferred to Step 5 (evaluation)
    """
    # TODO: Implement in evaluation step when we have chunk ordering
    pass
  
  def rerank_results(
    self,
    results: List[Tuple[float, str, Dict]],
    method: str = "none"  
  ) -> List[Tuple[float, str, Dict]]:
    """
    Re-rank retrieval results by custom criteria.

    Args:
        results: Results from retrieve()
        method: Ranking method
            "none" = no re-ranking (default)
            "diversity" = maximize result diversity
            "length" = prefer longer chunks
            "recency" = prefer newer documents
        
    Returns:
        Re-ranked results

    Why re-ranking?
    - Vector similarity isn't always the best metric
    - Different tasks need different ranking
    - Can combine multiple signals
    
    Example:
        results = retriever.retrieve("What is ML?", top_k=10)
    
        # Re-rank for diversity (avoid duplicate topics)
        reranked = retriever.rerank_results(results, method="diversity")
            
        # Keep top 5 diverse results
        final_results = reranked[:5]
        
    Note:
    - Extensible for future improvements
    - Currently placeholder, implement in Step 5+z
    """
    if method == "none":
      return results
    
    # TODO: Implement ranking methods in evaluation step
    return results
  
  def get_retrieval_stats(self) -> Dict[str, Any]:
    """
    Get statistics about the retrieval system.

    Returns:
        Dict with system statistics
        - total_vectors: Number of indexed chunks
        - embedding_dim: Embedding dimension
        - index_type: FAISS index type

    Example:
        stats = retriever.get_retrieval_stats()
        print(f"Indexed chunks: {stats['total_vectors']}")
        print(f"Embedding dim: {stats['embedding_dim']}")
    """
    return {
      'total_vectors': self.vector_store.vector_count,
      'embedding_dim': self.embedder.embedding_dim,
      'index_type': 'IndexFlatIP',
      'index_loaded': self.is_index_loaded()
    }

# Testing and examples
if __name__ == "__main__":
    print("=== Retriever Unit Tests ===\n")
    
    # Note: These tests assume index is already built
    # (Built by pipeline.py in practice)
    
    from embedder import Embedder
    from vector_db import FAISSVectorStore
    import numpy as np
    
    # Setup
    print("Setting up test retriever...")
    embedder = Embedder()
    vector_store = FAISSVectorStore(384)
    retriever = Retriever(embedder, vector_store)
    
    # Test 1: Check if index is loaded (should be False initially)
    print("\nTest 1: Index status")
    print(f"  Index loaded: {retriever.is_index_loaded()}")
    
    # Test 2: Get stats
    print("\nTest 2: System statistics")
    stats = retriever.get_retrieval_stats()
    print(f"  Stats: {stats}")
    
    # Test 3: Create dummy index for testing
    print("\nTest 3: Creating dummy index for testing...")
    dummy_chunks = [
        ("Machine learning is AI", {"chunk_id": 0}),
        ("Deep learning uses neural networks", {"chunk_id": 1}),
        ("Backpropagation trains networks", {"chunk_id": 2}),
    ]
    dummy_embeddings = np.random.randn(3, 384).astype(np.float32)
    vector_store.add_documents(dummy_chunks, dummy_embeddings)
    
    print(f"  Index now loaded: {retriever.is_index_loaded()}")
    
    # Test 4: Single query
    print("\nTest 4: Single query retrieval")
    results = retriever.retrieve("What is machine learning?", top_k=2)
    print(f"  Query: 'What is machine learning?'")
    print(f"  Results: {len(results)}")
    for score, chunk, meta in results:
        print(f"    [{score:.3f}] {chunk}")
    
    # Test 5: Batch retrieval
    print("\nTest 5: Batch retrieval")
    queries = ["What is ML?", "Explain deep learning"]
    all_results = retriever.retrieve_batch(queries, top_k=2)
    print(f"  Queries: {len(queries)}")
    print(f"  Results per query: {[len(r) for r in all_results]}")
    
    print("\n✓ Retriever tests complete!")