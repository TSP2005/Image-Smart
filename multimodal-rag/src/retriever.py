"""
Retriever Module - Hybrid retrieval with adaptive strategy
Implements token-efficient context building based on query intent
"""

import logging
from typing import List, Dict, Any, Optional
import json
import tiktoken

from .intent_classifier import IntentClassifier, QueryType
from .database import VectorDatabase
from .embeddings import EmbeddingGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """Hybrid retrieval with adaptive strategy based on query intent"""
    
    def __init__(
        self,
        database: VectorDatabase,
        embedding_generator: EmbeddingGenerator,
        intent_classifier: IntentClassifier,
        max_context_tokens: int = 1500
    ):
        """
        Initialize hybrid retriever
        
        Args:
            database: Vector database instance
            embedding_generator: Embedding generator instance
            intent_classifier: Intent classifier instance
            max_context_tokens: Maximum context token limit
        """
        self.db = database
        self.embedder = embedding_generator
        self.classifier = intent_classifier
        self.max_context_tokens = max_context_tokens
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
        except:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
        logger.info(f"Hybrid retriever initialized with max_context: {max_context_tokens} tokens")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        return len(self.tokenizer.encode(text))
    
    def retrieve(self, query: str, image_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Retrieve context based on query and intent
        
        Args:
            query: User query
            image_id: Optional specific image ID to query
            
        Returns:
            Retrieval results with context
        """
        # Classify query intent
        classification = self.classifier.get_classification_details(query)
        query_type = classification['query_type_enum']
        
        logger.info(f"Retrieving for query type: {query_type.value}")
        
        # Route to appropriate retrieval strategy
        if image_id:
            # Specific image query
            return self._retrieve_specific_image(query, image_id, query_type)
        elif query_type == QueryType.COUNT:
            # Count/aggregate queries need ALL images, not just top-k
            return self._retrieve_all_images(query, query_type)
        else:
            # Semantic search across all images
            return self._retrieve_semantic_search(query, query_type)
    
    def _retrieve_specific_image(
        self,
        query: str,
        image_id: str,
        query_type: QueryType
    ) -> Dict[str, Any]:
        """
        Retrieve context for specific image
        
        Args:
            query: User query
            image_id: Image identifier
            query_type: Classified query type
            
        Returns:
            Retrieval results
        """
        # Get image data
        image_data = self.db.get_by_id(image_id)
        
        if not image_data:
            return {
                'success': False,
                'error': f"Image {image_id} not found",
                'context': "",
                'query_type': query_type.value
            }
        
        # Build context based on query type
        context = self._build_context(query_type, [image_data])
        
        return {
            'success': True,
            'error': None,
            'context': context,
            'query_type': query_type.value,
            'images': [image_data],
            'token_count': self.count_tokens(context)
        }
    
    def _retrieve_all_images(
        self,
        query: str,
        query_type: QueryType
    ) -> Dict[str, Any]:
        """
        Retrieve ALL images from database - used for count/aggregate queries
        so the model has full knowledge of the entire collection.
        
        Args:
            query: User query
            query_type: Classified query type
            
        Returns:
            Retrieval results with all images
        """
        all_images = self.db.list_all_images()
        
        if not all_images:
            return {
                'success': False,
                'error': "No images in database",
                'context': "",
                'query_type': query_type.value
            }
        
        logger.info(f"Count query: loading all {len(all_images)} images into context")
        
        # Build compact context for all images (just counts + key objects)
        context_parts = []
        token_budget = 4000  # Larger budget for count queries
        
        for idx, image_data in enumerate(all_images):
            metadata = image_data.get('metadata', {})
            image_id = image_data.get('image_id', f'image_{idx}')
            structured_json = metadata.get('structured_summary_json', '{}')
            compressed = image_data.get('compressed_summary', '')
            
            try:
                import json
                structured = json.loads(structured_json) if isinstance(structured_json, str) else structured_json
            except:
                structured = {}
            
            # Very compact per-image context for count queries
            part = f"Image ID: {image_id}\n"
            part += f"People Count: {structured.get('people_count', 0)}\n"
            objects = ', '.join(structured.get('key_objects', [])[:5])
            part += f"Key Objects: {objects}\n"
            entities = ', '.join(structured.get('important_entities', [])[:3])
            if entities:
                part += f"Entities: {entities}\n"
            part += f"Summary: {compressed[:120]}\n"
            
            part_tokens = self.count_tokens(part)
            if token_budget - part_tokens < 0:
                logger.warning(f"Token budget hit at image {idx}/{len(all_images)}, truncating")
                break
            
            context_parts.append(part)
            token_budget -= part_tokens
        
        context = f"Total images in database: {len(all_images)}\n\n"
        context += "\n---\n".join(context_parts)
        
        return {
            'success': True,
            'error': None,
            'context': context,
            'query_type': query_type.value,
            'images': all_images,
            'token_count': self.count_tokens(context)
        }
    
    def _retrieve_semantic_search(
        self,
        query: str,
        query_type: QueryType,
        top_k: int = 20
    ) -> Dict[str, Any]:
        """
        Retrieve using semantic search
        
        Args:
            query: User query
            query_type: Classified query type
            top_k: Number of results (default 20 to cover more images)
            
        Returns:
            Retrieval results
        """
        # Get total image count and clamp top_k
        total = self.db.collection.count()
        top_k = min(top_k, total) if total > 0 else top_k
        
        # Generate query embedding
        query_embedding = self.embedder.generate_embedding(query)
        
        # Semantic search
        search_results = self.db.semantic_search(
            query_embedding=query_embedding.tolist(),
            top_k=top_k
        )
        
        if not search_results:
            return {
                'success': False,
                'error': "No results found",
                'context': "",
                'query_type': query_type.value
            }
        
        # Get full image data for results
        images = []
        for result in search_results:
            image_data = self.db.get_by_id(result['image_id'])
            if image_data:
                image_data['search_distance'] = result['distance']
                images.append(image_data)
        
        # Build context
        context = self._build_context(query_type, images)
        
        return {
            'success': True,
            'error': None,
            'context': context,
            'query_type': query_type.value,
            'images': images,
            'token_count': self.count_tokens(context)
        }
    
    def _build_context(
        self,
        query_type: QueryType,
        images: List[Dict[str, Any]]
    ) -> str:
        """
        Build token-efficient context based on query type
        
        Args:
            query_type: Type of query
            images: List of image data dictionaries
            
        Returns:
            Context string
        """
        if not images:
            return ""
        
        context_parts = []
        token_budget = self.max_context_tokens
        
        for idx, image_data in enumerate(images):
            metadata = image_data.get('metadata', {})
            
            # Extract data
            image_id = image_data.get('image_id', f'image_{idx}')
            structured_summary = image_data.get('structured_summary', {})
            compressed_summary = image_data.get('compressed_summary', '')
            raw_ocr = metadata.get('raw_ocr_text', '')
            raw_description = metadata.get('raw_image_description', '')
            
            # Build context based on query type
            if query_type == QueryType.COUNT:
                # Use structured summary for counts
                part = self._build_count_context(image_id, structured_summary)
            
            elif query_type == QueryType.TEXT:
                # Use raw OCR text
                part = self._build_text_context(image_id, raw_ocr, structured_summary)
            
            elif query_type == QueryType.CONTEXTUAL:
                # Use compressed summary + key entities
                part = self._build_contextual_context(
                    image_id, compressed_summary, structured_summary
                )
            
            else:  # SEARCH
                # Use compressed summary
                part = self._build_search_context(image_id, compressed_summary)
            
            # Check token budget
            part_tokens = self.count_tokens(part)
            
            if token_budget - part_tokens < 0:
                logger.warning(f"Token budget exceeded, truncating at image {idx}")
                break
            
            context_parts.append(part)
            token_budget -= part_tokens
        
        context = "\n\n---\n\n".join(context_parts)
        logger.info(f"Built context: {self.count_tokens(context)} tokens")
        
        return context
    
    def _build_count_context(self, image_id: str, structured_summary: Dict) -> str:
        """Build context for count questions"""
        context = f"Image ID: {image_id}\n\n"
        context += f"People Count: {structured_summary.get('people_count', 0)}\n"
        context += f"Key Objects: {', '.join(structured_summary.get('key_objects', []))}\n"
        
        if structured_summary.get('important_numbers'):
            context += f"Important Numbers: {', '.join(map(str, structured_summary.get('important_numbers', [])))}\n"
        
        return context
    
    def _build_text_context(
        self,
        image_id: str,
        raw_ocr: str,
        structured_summary: Dict
    ) -> str:
        """Build context for text extraction questions"""
        context = f"Image ID: {image_id}\n\n"
        
        # Use structured summary first
        text_summary = structured_summary.get('visible_text_summary', '')
        if text_summary:
            context += f"Text Summary: {text_summary}\n\n"
        
        # Add raw OCR if available and within budget
        if raw_ocr:
            context += f"Extracted Text:\n{raw_ocr[:500]}\n"  # Limit to 500 chars
        
        return context
    
    def _build_contextual_context(
        self,
        image_id: str,
        compressed_summary: str,
        structured_summary: Dict
    ) -> str:
        """Build context for contextual questions"""
        context = f"Image ID: {image_id}\n\n"
        context += f"Description: {compressed_summary}\n\n"
        
        # Add key structured info
        context += f"Scene Context: {structured_summary.get('scene_context', '')}\n"
        context += f"Key Objects: {', '.join(structured_summary.get('key_objects', []))}\n"
        
        if structured_summary.get('important_entities'):
            context += f"Entities: {', '.join(structured_summary.get('important_entities', []))}\n"
        
        return context
    
    def _build_search_context(self, image_id: str, compressed_summary: str) -> str:
        """Build context for search queries"""
        context = f"Image ID: {image_id}\n\n"
        context += f"{compressed_summary}\n"
        return context


def test_retriever():
    """Test retriever functionality"""
    print("Retriever module test - requires database and embeddings setup")
    print("Use integration tests in main application")


if __name__ == "__main__":
    test_retriever()
