"""
Intent Classifier - Classify user queries for adaptive retrieval
Determines query type to optimize retrieval strategy
"""

import logging
from typing import Dict, List
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Query type enumeration"""
    COUNT = "count_question"
    TEXT = "text_question"
    CONTEXTUAL = "contextual_question"
    SEARCH = "search_query"


class IntentClassifier:
    """Classify user queries into types for adaptive retrieval"""
    
    def __init__(self):
        """Initialize intent classifier with keyword patterns"""
        
        # Count question keywords
        self.count_keywords = [
            "how many", "count", "number of", "total", "quantity",
            "how much", "amount of", "how few", "several"
        ]
        
        # Text extraction keywords
        self.text_keywords = [
            "what does the text say", "what text", "read the text",
            "what is written", "visible text", "text content", 
            "words visible", "what's written", "text on",
            "read", "says", "written"
        ]
        
        # Contextual keywords
        self.contextual_keywords = [
            "what is happening", "describe", "what's in", "scene",
            "context", "situation", "what kind of", "type of",
            "what are", "what is the", "tell me about", "explain",
            "looks like", "appears to be"
        ]
        
        logger.info("Intent classifier initialized")
    
    def classify(self, query: str) -> QueryType:
        """
        Classify query into type
        
        Args:
            query: User query string
            
        Returns:
            QueryType enum
        """
        query_lower = query.lower().strip()
        
        # Check for count questions (highest priority)
        if self._is_count_question(query_lower):
            logger.info(f"Classified as COUNT: {query[:50]}")
            return QueryType.COUNT
        
        # Check for text extraction questions
        if self._is_text_question(query_lower):
            logger.info(f"Classified as TEXT: {query[:50]}")
            return QueryType.TEXT
        
        # Check for contextual questions
        if self._is_contextual_question(query_lower):
            logger.info(f"Classified as CONTEXTUAL: {query[:50]}")
            return QueryType.CONTEXTUAL
        
        # Default to search
        logger.info(f"Classified as SEARCH: {query[:50]}")
        return QueryType.SEARCH
    
    def _is_count_question(self, query: str) -> bool:
        """Check if query is a count question"""
        return any(keyword in query for keyword in self.count_keywords)
    
    def _is_text_question(self, query: str) -> bool:
        """Check if query is about text extraction"""
        return any(keyword in query for keyword in self.text_keywords)
    
    def _is_contextual_question(self, query: str) -> bool:
        """Check if query is contextual"""
        return any(keyword in query for keyword in self.contextual_keywords)
    
    def get_classification_details(self, query: str) -> Dict:
        """
        Get detailed classification with confidence
        
        Args:
            query: User query
            
        Returns:
            Classification details dictionary
        """
        query_type = self.classify(query)
        
        # Calculate simple confidence based on keyword matches
        query_lower = query.lower()
        
        count_matches = sum(1 for k in self.count_keywords if k in query_lower)
        text_matches = sum(1 for k in self.text_keywords if k in query_lower)
        contextual_matches = sum(1 for k in self.contextual_keywords if k in query_lower)
        
        total_matches = count_matches + text_matches + contextual_matches
        
        return {
            'query_type': query_type.value,
            'query_type_enum': query_type,
            'confidence': 'high' if total_matches > 0 else 'low',
            'keyword_matches': {
                'count': count_matches,
                'text': text_matches,
                'contextual': contextual_matches
            }
        }


def test_classifier():
    """Test intent classifier"""
    classifier = IntentClassifier()
    
    test_queries = [
        "How many people are in this image?",
        "What does the text say?",
        "Describe what you see in the image",
        "Find images of meetings",
        "Count the number of laptops",
        "What is written on the whiteboard?",
        "What is happening in this scene?",
        "Search for office images"
    ]
    
    print("\n=== Intent Classification Tests ===\n")
    
    for query in test_queries:
        details = classifier.get_classification_details(query)
        print(f"Query: {query}")
        print(f"Type: {details['query_type']}")
        print(f"Confidence: {details['confidence']}")
        print(f"Matches: {details['keyword_matches']}")
        print("-" * 50)


if __name__ == "__main__":
    test_classifier()
