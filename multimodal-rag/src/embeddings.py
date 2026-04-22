"""
Embeddings Module - Generate embeddings for semantic search
Uses sentence-transformers for CPU-optimized embeddings
"""

import logging
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate embeddings using sentence-transformers"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding generator
        
        Args:
            model_name: HuggingFace model name
        """
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")
        
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"Embedding model loaded. Dimension: {self.dimension}")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        try:
            if not text or not text.strip():
                # Return zero vector for empty text
                return np.zeros(self.dimension)
            
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return np.zeros(self.dimension)
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for multiple texts
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing
            
        Returns:
            Array of embeddings (shape: [len(texts), dimension])
        """
        try:
            if not texts:
                return np.array([])
            
            # Replace empty texts with placeholder
            processed_texts = [text if text and text.strip() else " " for text in texts]
            
            embeddings = self.model.encode(
                processed_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=len(texts) > 10
            )
            
            logger.info(f"Generated {len(embeddings)} embeddings")
            return embeddings
            
        except Exception as e:
            logger.error(f"Batch embedding generation failed: {e}")
            return np.zeros((len(texts), self.dimension))
    
    def get_dimension(self) -> int:
        """Get embedding dimension"""
        return self.dimension


def test_embeddings():
    """Test embedding generation"""
    generator = EmbeddingGenerator()
    
    # Single text
    text = "This is a test sentence for embedding generation"
    embedding = generator.generate_embedding(text)
    print(f"Single embedding shape: {embedding.shape}")
    print(f"First 5 values: {embedding[:5]}")
    
    # Multiple texts
    texts = [
        "First sentence",
        "Second sentence",
        "Third sentence"
    ]
    embeddings = generator.generate_embeddings(texts)
    print(f"\nBatch embeddings shape: {embeddings.shape}")
    
    # Test similarity
    from numpy.linalg import norm
    
    def cosine_similarity(a, b):
        return np.dot(a, b) / (norm(a) * norm(b))
    
    sim = cosine_similarity(embeddings[0], embeddings[1])
    print(f"\nSimilarity between first two: {sim:.4f}")


if __name__ == "__main__":
    test_embeddings()
