"""
RAG Module - Main RAG pipeline orchestrating all components
Coordinates image processing, summarization, storage, and query handling
"""

import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
import uuid
from datetime import datetime

from .ocr import OCRProcessor
from .vision import VisionProcessor
from .summarizer import SummarizerProcessor
from .embeddings import EmbeddingGenerator
from .database import VectorDatabase
from .intent_classifier import IntentClassifier
from .retriever import HybridRetriever

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalRAG:
    """Main RAG pipeline for multimodal image processing and retrieval"""
    
    def __init__(
        self,
        groq_api_key: str,
        db_path: str,
        groq_vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        groq_chat_model: str = "llama-3.3-70b-versatile",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        tesseract_cmd: Optional[str] = None,
        max_context_tokens: int = 4000
    ):
        """
        Initialize RAG pipeline
        
        Args:
            groq_api_key: Groq API key
            db_path: Path to ChromaDB storage
            groq_vision_model: Vision model name
            groq_chat_model: Chat model name
            embedding_model: Embedding model name
            tesseract_cmd: Path to Tesseract executable (optional)
            max_context_tokens: Maximum context tokens
        """
        logger.info("Initializing Multimodal RAG System...")
        
        # Initialize components
        self.ocr = OCRProcessor(tesseract_cmd=tesseract_cmd)
        self.vision = VisionProcessor(api_key=groq_api_key, model=groq_vision_model)
        self.summarizer = SummarizerProcessor(api_key=groq_api_key, model=groq_chat_model)
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        self.db = VectorDatabase(db_path=db_path)
        self.classifier = IntentClassifier()
        self.retriever = HybridRetriever(
            database=self.db,
            embedding_generator=self.embedder,
            intent_classifier=self.classifier,
            max_context_tokens=max_context_tokens
        )
        
        # Chat setup
        self.chat_client = self.summarizer.client  # Reuse Groq client
        self.chat_model = groq_chat_model
        
        logger.info("Multimodal RAG System initialized successfully")
    
    def process_image(self, image_path: str, image_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Process image through full pipeline
        
        Args:
            image_path: Path to image file
            image_id: Optional custom image ID
            
        Returns:
            Processing results dictionary
        """
        if not image_id:
            image_id = f"img_{uuid.uuid4().hex[:12]}"
        
        logger.info(f"Processing image: {image_path} (ID: {image_id})")
        
        result = {
            'image_id': image_id,
            'image_path': image_path,
            'success': False,
            'errors': [],
            'warnings': []
        }
        
        try:
            # Step 1: OCR (with timeout handling)
            logger.info("Step 1: Running OCR...")
            ocr_result = self.ocr.extract_text(image_path)
            
            # Handle OCR timeout gracefully
            if ocr_result.get('timeout', False):
                logger.warning("OCR timeout - continuing with empty OCR text")
                result['warnings'].append(f"OCR timeout after 30 seconds - skipped OCR extraction")
                result['ocr_text'] = ''
                result['ocr_confidence'] = 0
                result['ocr_success'] = False
                result['total_words'] = 0
            elif not ocr_result['success']:
                logger.warning(f"OCR failed: {ocr_result['error']}")
                result['warnings'].append(f"OCR failed: {ocr_result['error']}")
                result['ocr_text'] = ''
                result['ocr_confidence'] = 0
                result['ocr_success'] = False
                result['total_words'] = 0
            else:
                result['ocr_text'] = ocr_result['text']
                result['ocr_confidence'] = ocr_result['confidence']
                result['ocr_success'] = ocr_result['success']
                result['total_words'] = ocr_result.get('total_words', 0)
            
            # Step 2: Vision Description
            logger.info("Step 2: Generating vision description...")
            vision_result = self.vision.describe_image(image_path)
            result['image_description'] = vision_result['description']
            result['vision_success'] = vision_result['success']
            
            if not vision_result['success']:
                result['errors'].append(f"Vision failed: {vision_result['error']}")
                # Vision is critical - fail if it doesn't work
                return result
            
            # Step 3: Dual Summaries
            logger.info("Step 3: Generating dual summaries...")
            summaries = self.summarizer.generate_dual_summaries(
                ocr_text=result['ocr_text'],  # May be empty if OCR timed out
                image_description=vision_result['description']
            )
            
            result['structured_summary'] = summaries['structured_summary']
            result['structured_summary_json'] = summaries['structured_summary_json']
            result['compressed_summary'] = summaries['compressed_summary']
            result['compressed_token_count'] = summaries['compressed_token_count']
            
            # Step 4: Generate Embedding
            logger.info("Step 4: Generating embedding...")
            embedding = self.embedder.generate_embedding(summaries['compressed_summary'])
            result['embedding'] = embedding
            
            # Step 5: Store in Database
            logger.info("Step 5: Storing in database...")
            db_success = self.db.insert_image(
                image_id=image_id,
                image_path=image_path,
                raw_ocr_text=result['ocr_text'],
                raw_image_description=vision_result['description'],
                structured_summary_json=summaries['structured_summary_json'],
                compressed_summary=summaries['compressed_summary'],
                embedding=embedding.tolist()
            )
            
            result['db_success'] = db_success
            
            if not db_success:
                result['errors'].append("Database insertion failed")
            
            # Overall success (OCR timeout is OK, only vision and DB are critical)
            result['success'] = vision_result['success'] and db_success
            
            logger.info(f"Image processing complete. Success: {result['success']}")
            if result['warnings']:
                logger.info(f"Warnings: {result['warnings']}")
            
            return result
            
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            result['errors'].append(str(e))
            return result
    
    def query(
        self,
        query: str,
        image_id: Optional[str] = None,
        top_k: int = 5,
        system_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            query: User query
            image_id: Optional specific image to query
            top_k: Number of results for search
            system_prompt: Optional custom system prompt
            
        Returns:
            Query results with response
        """
        logger.info(f"Processing query: {query[:100]}")
        
        try:
            # Step 1: Retrieve context
            retrieval_result = self.retriever.retrieve(query, image_id)
            
            if not retrieval_result['success']:
                return {
                    'success': False,
                    'error': retrieval_result['error'],
                    'response': "I couldn't find any relevant images for your query."
                }
            
            context = retrieval_result['context']
            query_type = retrieval_result['query_type']
            
            logger.info(f"Retrieved context: {retrieval_result['token_count']} tokens")
            
            # Step 2: Generate response
            if not system_prompt:
                from config import CHATBOT_SYSTEM_PROMPT
                system_prompt = CHATBOT_SYSTEM_PROMPT
            
            response = self._generate_response(
                query=query,
                context=context,
                system_prompt=system_prompt
            )
            
            return {
                'success': True,
                'error': None,
                'response': response,
                'query_type': query_type,
                'context_tokens': retrieval_result['token_count'],
                'images_retrieved': len(retrieval_result.get('images', []))
            }
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'response': "I encountered an error processing your query."
            }
    
    def _generate_response(
        self,
        query: str,
        context: str,
        system_prompt: str
    ) -> str:
        """
        Generate response using LLM
        
        Args:
            query: User query
            context: Retrieved context
            system_prompt: System prompt
            
        Returns:
            Generated response
        """
        try:
            messages = [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": f"""Context from images:

{context}

---

User Question: {query}

Answer based ONLY on the context above. Be precise and factual."""
                }
            ]
            
            response = self.chat_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0.3,
                max_tokens=512
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return "I encountered an error generating a response."
    
    def search_images(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Semantic search for images
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            Search results
        """
        try:
            query_embedding = self.embedder.generate_embedding(query)
            results = self.db.semantic_search(
                query_embedding=query_embedding.tolist(),
                top_k=top_k
            )
            
            return {
                'success': True,
                'results': results,
                'count': len(results)
            }
            
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'results': []
            }
    
    def get_image_data(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Get image data by ID"""
        return self.db.get_by_id(image_id)
    
    def list_images(self) -> List[Dict[str, Any]]:
        """List all images"""
        return self.db.list_all_images()
    
    def delete_image(self, image_id: str) -> bool:
        """Delete image"""
        return self.db.delete_image(image_id)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        return self.db.get_stats()


def test_rag():
    """Test RAG system (requires API key and test image)"""
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        print("GROQ_API_KEY not found")
        return
    
    # Initialize RAG
    rag = MultimodalRAG(
        groq_api_key=api_key,
        db_path="./test_db"
    )
    
    print("RAG system initialized successfully")
    print(f"Stats: {rag.get_stats()}")


if __name__ == "__main__":
    test_rag()
