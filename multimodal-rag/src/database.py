"""
Database Module - ChromaDB operations for multi-field storage
Stores raw OCR, descriptions, structured summaries, and compressed summaries
"""

import logging
from typing import List, Dict, Optional, Any
from pathlib import Path
import json
from datetime import datetime
import chromadb
from chromadb.config import Settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorDatabase:
    """ChromaDB operations for multimodal image storage"""
    
    def __init__(self, db_path: str, collection_name: str = "multimodal_images"):
        """
        Initialize vector database
        
        Args:
            db_path: Path to ChromaDB storage
            collection_name: Name of the collection
        """
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        
        self.collection_name = collection_name
        
        logger.info(f"Initializing ChromaDB at {db_path}")
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.db_path),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Multimodal image storage with dual summaries"}
        )
        
        logger.info(f"Collection '{collection_name}' ready. Current count: {self.collection.count()}")
    
    def insert_image(
        self,
        image_id: str,
        image_path: str,
        raw_ocr_text: str,
        raw_image_description: str,
        structured_summary_json: str,
        compressed_summary: str,
        embedding: List[float]
    ) -> bool:
        """
        Insert image data into database
        
        Args:
            image_id: Unique identifier for image
            image_path: Path to image file
            raw_ocr_text: Raw OCR extracted text
            raw_image_description: Raw vision model description
            structured_summary_json: JSON string of structured summary
            compressed_summary: Compressed summary for retrieval
            embedding: Embedding vector of compressed summary
            
        Returns:
            Success boolean
        """
        try:
            timestamp = datetime.now().isoformat()
            
            # Prepare metadata
            metadata = {
                'image_id': image_id,
                'image_path': image_path,
                'raw_ocr_text': raw_ocr_text[:1000],  # Limit for storage
                'raw_image_description': raw_image_description[:1000],
                'structured_summary_json': structured_summary_json,
                'timestamp': timestamp
            }
            
            # Add to collection
            self.collection.add(
                ids=[image_id],
                embeddings=[embedding],
                documents=[compressed_summary],
                metadatas=[metadata]
            )
            
            logger.info(f"Inserted image: {image_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to insert image {image_id}: {e}")
            return False
    
    def semantic_search(
        self,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic search
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            
        Returns:
            List of search results with metadata
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self.collection.count())
            )
            
            # Format results
            formatted_results = []
            
            if results['ids'] and results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    result = {
                        'image_id': results['ids'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else 0,
                        'compressed_summary': results['documents'][0][i],
                        'metadata': results['metadatas'][0][i]
                    }
                    formatted_results.append(result)
            
            logger.info(f"Semantic search returned {len(formatted_results)} results")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Semantic search failed: {e}")
            return []
    
    def get_by_id(self, image_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve image data by ID
        
        Args:
            image_id: Image identifier
            
        Returns:
            Image data dictionary or None
        """
        try:
            results = self.collection.get(
                ids=[image_id],
                include=['embeddings', 'documents', 'metadatas']
            )
            
            if not results['ids']:
                return None
            
            data = {
                'image_id': results['ids'][0],
                'compressed_summary': results['documents'][0],
                'embedding': results['embeddings'][0] if 'embeddings' in results else None,
                'metadata': results['metadatas'][0]
            }
            
            # Parse structured summary
            if 'structured_summary_json' in data['metadata']:
                try:
                    data['structured_summary'] = json.loads(
                        data['metadata']['structured_summary_json']
                    )
                except:
                    data['structured_summary'] = {}
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to retrieve image {image_id}: {e}")
            return None
    
    def delete_image(self, image_id: str) -> bool:
        """
        Delete image from database
        
        Args:
            image_id: Image identifier
            
        Returns:
            Success boolean
        """
        try:
            self.collection.delete(ids=[image_id])
            logger.info(f"Deleted image: {image_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete image {image_id}: {e}")
            return False
    
    def list_all_images(self) -> List[Dict[str, Any]]:
        """
        List all images in database, sorted by timestamp (newest first).
        Also fetches embeddings for KNN categorization.
        """
        try:
            results = self.collection.get(
                include=['metadatas', 'documents', 'embeddings']
            )

            ids = results.get('ids') or []
            docs = results.get('documents') or []
            metas = results.get('metadatas') or []
            # Never evaluate numpy array as bool — use explicit None check
            raw_embeddings = results.get('embeddings')
            has_embeddings = raw_embeddings is not None

            images = []
            for i, image_id in enumerate(ids):
                # Safe embedding extraction
                emb = None
                if has_embeddings:
                    try:
                        e = raw_embeddings[i]
                        # Convert to plain list; works for numpy arrays and lists alike
                        emb = list(e) if e is not None else None
                    except Exception:
                        emb = None

                images.append({
                    'image_id': image_id,
                    'compressed_summary': docs[i] if i < len(docs) else '',
                    'embedding': emb,
                    'metadata': metas[i] if i < len(metas) else {}
                })

            # Sort by timestamp (newest first)
            images.sort(key=lambda x: x['metadata'].get('timestamp', ''), reverse=True)

            logger.info(f"Retrieved {len(images)} images from database")
            return images

        except Exception as e:
            logger.error(f"Error listing images: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []


    
    def save_category(self, image_id: str, category: str, confidence: float) -> bool:
        """
        Persist KNN category result into the image's metadata in ChromaDB.
        Called once after KNN runs so future loads don't need to recompute.
        
        Args:
            image_id: Image identifier
            category: Category name string
            confidence: Confidence score 0-1
            
        Returns:
            Success boolean
        """
        try:
            existing = self.collection.get(ids=[image_id], include=['metadatas'])
            if not existing['ids']:
                return False
            metadata = existing['metadatas'][0]
            metadata['category'] = category
            metadata['category_confidence'] = round(float(confidence), 4)
            self.collection.update(ids=[image_id], metadatas=[metadata])
            return True
        except Exception as e:
            logger.error(f"Failed to save category for {image_id}: {e}")
            return False


    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics
        
        Returns:
            Statistics dictionary
        """
        return {
            'collection_name': self.collection_name,
            'total_images': self.collection.count(),
            'db_path': str(self.db_path)
        }
    
    def clear_collection(self) -> bool:
        """
        Clear all data from collection (use with caution)
        
        Returns:
            Success boolean
        """
        try:
            # Delete and recreate collection
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Multimodal image storage with dual summaries"}
            )
            logger.info(f"Cleared collection: {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False


def test_database():
    """Test database functionality"""
    import tempfile
    import numpy as np
    
    # Create temporary database
    with tempfile.TemporaryDirectory() as tmpdir:
        db = VectorDatabase(db_path=tmpdir)
        
        # Test insertion
        test_embedding = np.random.rand(384).tolist()
        
        success = db.insert_image(
            image_id="test_001",
            image_path="/path/to/test.jpg",
            raw_ocr_text="Test OCR text",
            raw_image_description="Test description",
            structured_summary_json='{"key_objects": ["test"], "people_count": 1}',
            compressed_summary="This is a test compressed summary for retrieval",
            embedding=test_embedding
        )
        
        print(f"Insertion: {success}")
        
        # Test retrieval
        data = db.get_by_id("test_001")
        print(f"\nRetrieved data: {data['image_id']}")
        
        # Test stats
        stats = db.get_stats()
        print(f"\nDatabase stats: {stats}")


if __name__ == "__main__":
    test_database()
