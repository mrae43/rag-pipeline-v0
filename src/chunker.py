import re
from typing import List, Tuple

def clean_text(text: str) -> str:
  """Basic text cleaning.
  
  Removes:
  - Loading/trailing white spaces
  - Multiple consecutive spaces/newlines/tabs

  Why: PDFs and web content have messy formatting.
  Clean input -> better embeddings 
  """

  text = re.sub(r'\s+', ' ', text.strip())
  return text

def fixed_size_chunk(
    text: str,
    chunk_size: int = 512,
    overlap: int = 100
) -> List[Tuple[str, dict]]:
    """
    Split text into fixed-size overlapping chunks.

    Args:
        text: Raw document text
        chunk_size: Words per chunk (512 is standard)
        overlap: Words repeated between chunks (100 is standard)
    
    Returns:
        List of (chunk_text, metadata) tuples
    
    Why overlap:
    - Preserves context at chunk boundaries
    - Embedding model gets richer semantic understanding
    - Better vector search results

    Example: 
      text = "The quick brown fox jumps over the lazy dog"
      chunks = fixed_size_chunk(text, chunk_size=5, overlap=2)
          
      CHUNK 1: "The quick brown fox jumps" (words 0-4)
      CHUNK 2: "fox jumps over the lazy"    (words 3-7, overlap=2)
      CHUNK 3: "lazy dog"                   (words 6-8, last chunk)
    """

    words = text.split()
    chunks = []

    step_size = chunk_size - overlap

    for i in range(0, len(words), step_size):
      # Extract chunk_size words starting at position i
      chunk_words = words[i : i + chunk_size]
      chunk_text = ' '.join(chunk_words)

      # Create metadata for tracking
      metadata = {
        'chunk_id': len(chunks),         # Position in chunk list
        'start_idx': i,                  # Starting word position   
        'end_idx': i + len(chunk_words), # Ending word position
        'total_words': len(words)        # Total words in document
      }

      # Add cleaned chunk and it's metadata
      chunks.append((clean_text(chunk_text), metadata))

    return chunks

# Optional: Test the chunker (for learning)
# BETTER TEST with debugging
if __name__ == "__main__":
    # Create exactly 1000 words
    words_list = [f"word{i}" for i in range(1000)]
    sample_text = " ".join(words_list)
    
    print(f"DEBUG: Created text with {len(words_list)} words")
    print(f"DEBUG: Text length (chars): {len(sample_text)}")
    
    # Test chunking
    chunks = fixed_size_chunk(sample_text, chunk_size=512, overlap=100)
    
    print(f"DEBUG: After split(): {len(sample_text.split())} words")
    print(f"DEBUG: Total chunks created: {len(chunks)}")
    
    # Show step-by-step
    words = sample_text.split()
    step_size = 512 - 100
    print(f"DEBUG: step_size = {step_size}")
    
    for i in range(0, len(words), step_size):
        print(f"DEBUG: i={i}, chunk_words={len(words[i:i+512])} words")
        if i + step_size >= len(words):
            print(f"  → LAST CHUNK")
            break
    
    # Show first few chunks
    for j, (chunk_text, meta) in enumerate(chunks[:3]):
        print(f"\nCHUNK {j}: {len(chunk_text.split())} words")
        print(f"  Start: {meta['start_idx']}, End: {meta['end_idx']}")
        print(f"  Preview: {chunk_text[:100]}...")
